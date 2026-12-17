"""Deep Q-learning for the ROV, adapted from the CartPole course example."""

# ruff: noqa: N999

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rov_gym_env.features import OBSERVATION_SIZE


class Transition(NamedTuple):
    state: np.ndarray
    action: int
    next_state: np.ndarray
    reward: float
    done: bool


class ExperienceBuffer:
    """Fixed-capacity replay memory, sampled uniformly without replacement."""

    def __init__(self, max_capacity: int):
        if isinstance(max_capacity, bool) or not isinstance(max_capacity, int) or max_capacity < 1:
            raise ValueError("max_capacity must be a positive integer")
        self.buffer: deque[Transition] = deque(maxlen=max_capacity)

    def add_experience(
        self,
        state: np.ndarray,
        action: int,
        next_state: np.ndarray,
        reward: float,
        done: bool,
    ) -> None:
        self.buffer.append(
            Transition(
                state.copy(),
                int(action),
                next_state.copy(),
                float(reward),
                bool(done),
            )
        )

    def get_random_samples(
        self,
        sample_size: int,
        rng: np.random.Generator,
    ) -> list[Transition]:
        if not 1 <= sample_size <= len(self.buffer):
            raise ValueError("sample_size must be between 1 and the replay size")
        indices = rng.choice(len(self.buffer), size=sample_size, replace=False)
        transitions = tuple(self.buffer)
        return [transitions[int(index)] for index in indices]

    def __len__(self) -> int:
        return len(self.buffer)


class Deep_Q_Network(nn.Module):
    """MLP that estimates a Q-value for each discretized ROV action."""

    def __init__(self, observation_size: int, action_count: int, hidden_size: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_count),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.layers(state)


class DQNController:
    """Epsilon-greedy DQN with replay, a target network, and Huber loss."""

    CHECKPOINT_VERSION = 3
    OBSERVATION_SCALE = np.asarray(
        [
            5.0, 5.0, 5.0,
            1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0,
            0.07, 0.2,
            5.0, 5.0, 5.0,
            1.0, 1.0, 1.0,
            1.0, 1.0, 1.0,
        ],
        dtype=np.float32,
    )

    def __init__(
        self,
        gamma: float = 0.95,
        epsilon: float = 0.25,
        epsilon_decay: float = 0.98,
        epsilon_min: float = 0.02,
        action_granularity: int = 3,
        learning_rate: float = 1e-3,
        hidden_size: int = 128,
        replay_capacity: int = 10000,
        batch_size: int = 32,
        target_update_interval: int = 250,
    ):
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if not 0.0 <= epsilon <= 1.0 or not 0.0 <= epsilon_min <= 1.0:
            raise ValueError("epsilon values must be in [0, 1]")
        if not 0.0 <= epsilon_decay <= 1.0:
            raise ValueError("epsilon_decay must be in [0, 1]")
        if not np.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive and finite")
        for name, value in (
            ("action_granularity", action_granularity),
            ("hidden_size", hidden_size),
            ("replay_capacity", replay_capacity),
            ("batch_size", batch_size),
            ("target_update_interval", target_update_interval),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if action_granularity < 2:
            raise ValueError("action_granularity must be at least 2")
        if replay_capacity < batch_size:
            raise ValueError("replay_capacity must be at least batch_size")

        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.epsilon_min = float(epsilon_min)
        self.action_granularity = action_granularity
        self.learning_rate = float(learning_rate)
        self.hidden_size = hidden_size
        self.replay_capacity = replay_capacity
        self.batch_size = batch_size
        self.target_update_interval = target_update_interval
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        action_values = np.linspace(-1.0, 1.0, action_granularity, dtype=np.float32)
        self.actions = np.asarray(
            [
                [left, right, rail]
                for left in action_values
                for right in action_values
                for rail in action_values
            ],
            dtype=np.float32,
        )
        self.rng = np.random.default_rng()

        self.online_network = self._make_network().to(self.device)
        self.target_network = self._make_network().to(self.device)
        self.target_network.load_state_dict(self.online_network.state_dict())
        self.target_network.eval()
        self.optimizer = torch.optim.RMSprop(
            self.online_network.parameters(),
            lr=self.learning_rate,
        )
        self.replay_buffer = ExperienceBuffer(self.replay_capacity)
        self.training_steps = 0
        self.last_loss: float | None = None

    def _make_network(self) -> Deep_Q_Network:
        return Deep_Q_Network(
            OBSERVATION_SIZE,
            len(self.actions),
            self.hidden_size,
        )

    @staticmethod
    def _validate_observation(observation: np.ndarray) -> np.ndarray:
        observation = np.asarray(observation, dtype=np.float32)
        if (
            observation.shape != (OBSERVATION_SIZE,)
            or not np.isfinite(observation).all()
        ):
            raise ValueError(
                f"observation must be a finite {OBSERVATION_SIZE}-vector"
            )
        return observation

    def _network_input(self, observations: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(
            observations / self.OBSERVATION_SCALE,
            dtype=torch.float32,
            device=self.device,
        )

    def _greedy_action_index(self, observation: np.ndarray) -> int:
        observation = self._validate_observation(observation)
        with torch.no_grad():
            action_values = self.online_network(
                self._network_input(observation[np.newaxis, :])
            )
        return int(torch.argmax(action_values, dim=1).item())

    def greedy_action(self, observation: np.ndarray) -> np.ndarray:
        return self.actions[self._greedy_action_index(observation)].copy()

    def act(self, observation: np.ndarray, explore: bool = True) -> np.ndarray:
        observation = self._validate_observation(observation)
        if explore and self.rng.random() < self.epsilon:
            action_index = int(self.rng.integers(len(self.actions)))
        else:
            action_index = self._greedy_action_index(observation)
        return self.actions[action_index].copy()

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def update(
        self,
        observation: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_observation: np.ndarray,
        terminated: bool,
        truncated: bool,
    ) -> float | None:
        observation = self._validate_observation(observation)
        next_observation = self._validate_observation(next_observation)
        action = np.asarray(action, dtype=np.float32)
        if (
            action.shape != (3,)
            or not np.isfinite(action).all()
            or np.any(action < -1.0)
            or np.any(action > 1.0)
        ):
            raise ValueError("action must be a finite vector in [-1, 1]^3")
        reward = float(reward)
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")

        action_index = int(np.argmin(np.sum((self.actions - action) ** 2, axis=1)))
        done = bool(terminated or truncated)
        self.replay_buffer.add_experience(
            observation,
            action_index,
            next_observation,
            reward,
            done,
        )
        if len(self.replay_buffer) < self.batch_size:
            return None

        batch = self.replay_buffer.get_random_samples(self.batch_size, self.rng)
        state_batch = self._network_input(np.stack([item.state for item in batch]))
        action_batch = torch.as_tensor(
            [item.action for item in batch],
            dtype=torch.int64,
            device=self.device,
        )
        next_state_batch = self._network_input(
            np.stack([item.next_state for item in batch])
        )
        reward_batch = torch.as_tensor(
            [item.reward for item in batch],
            dtype=torch.float32,
            device=self.device,
        )
        done_mask = torch.as_tensor(
            [item.done for item in batch],
            dtype=torch.bool,
            device=self.device,
        )

        state_action_values = self.online_network(state_batch).gather(
            1,
            action_batch.unsqueeze(1),
        ).squeeze(1)
        next_state_values = torch.zeros(
            self.batch_size,
            dtype=torch.float32,
            device=self.device,
        )
        with torch.no_grad():
            if torch.any(~done_mask):
                next_state_values[~done_mask] = self.target_network(
                    next_state_batch[~done_mask]
                ).max(dim=1).values
        expected_values = reward_batch + self.gamma * next_state_values

        loss = F.smooth_l1_loss(state_action_values, expected_values)
        self.optimizer.zero_grad()
        loss.backward()
        for parameter in self.online_network.parameters():
            if parameter.grad is not None:
                parameter.grad.data.clamp_(-1.0, 1.0)
        self.optimizer.step()

        self.training_steps += 1
        if self.training_steps % self.target_update_interval == 0:
            self.target_network.load_state_dict(self.online_network.state_dict())

        self.last_loss = float(loss.detach().item())
        return self.last_loss


DQLController = DQNController


def save_dqn_controller(controller: DQNController, path: str | Path) -> None:
    """Save network weights and inference metadata without pickle serialization."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = controller.online_network.state_dict()
    arrays = {
        "format_version": np.asarray(controller.CHECKPOINT_VERSION),
        "algorithm": np.asarray(type(controller).__name__),
        "observation_size": np.asarray(OBSERVATION_SIZE),
        "gamma": np.asarray(controller.gamma),
        "epsilon": np.asarray(controller.epsilon),
        "epsilon_decay": np.asarray(controller.epsilon_decay),
        "epsilon_min": np.asarray(controller.epsilon_min),
        "action_granularity": np.asarray(controller.action_granularity),
        "learning_rate": np.asarray(controller.learning_rate),
        "hidden_size": np.asarray(controller.hidden_size),
        "replay_capacity": np.asarray(controller.replay_capacity),
        "batch_size": np.asarray(controller.batch_size),
        "target_update_interval": np.asarray(controller.target_update_interval),
        "training_steps": np.asarray(controller.training_steps),
        "parameter_names": np.asarray(list(state), dtype=np.str_),
    }
    for index, value in enumerate(state.values()):
        arrays[f"parameter_{index}"] = value.detach().cpu().numpy()

    with path.open("wb") as checkpoint:
        np.savez_compressed(checkpoint, **arrays)


def load_dqn_controller(path: str | Path) -> DQNController:
    """Load a DQN checkpoint created by :func:`save_dqn_controller`."""
    with np.load(path, allow_pickle=False) as checkpoint:
        if int(checkpoint["format_version"].item()) != DQNController.CHECKPOINT_VERSION:
            raise ValueError(
                "Unsupported DQN checkpoint version; retrain with the current network"
            )
        if str(checkpoint["algorithm"].item()) != DQNController.__name__:
            raise ValueError("Checkpoint does not contain a DQN controller")
        if int(checkpoint["observation_size"].item()) != OBSERVATION_SIZE:
            raise ValueError("DQN checkpoint observation size is incompatible")

        controller = DQNController(
            gamma=float(checkpoint["gamma"].item()),
            epsilon=float(checkpoint["epsilon"].item()),
            epsilon_decay=float(checkpoint["epsilon_decay"].item()),
            epsilon_min=float(checkpoint["epsilon_min"].item()),
            action_granularity=int(checkpoint["action_granularity"].item()),
            learning_rate=float(checkpoint["learning_rate"].item()),
            hidden_size=int(checkpoint["hidden_size"].item()),
            replay_capacity=int(checkpoint["replay_capacity"].item()),
            batch_size=int(checkpoint["batch_size"].item()),
            target_update_interval=int(checkpoint["target_update_interval"].item()),
        )
        controller.training_steps = int(checkpoint["training_steps"].item())
        current_state = controller.online_network.state_dict()
        parameter_names = [str(name) for name in checkpoint["parameter_names"]]
        if parameter_names != list(current_state):
            raise ValueError("DQN checkpoint network parameters are incompatible")

        loaded_state = {}
        for index, name in enumerate(parameter_names):
            value = checkpoint[f"parameter_{index}"]
            if value.shape != tuple(current_state[name].shape):
                raise ValueError(f"Invalid shape for DQN checkpoint parameter {name!r}")
            if not np.isfinite(value).all():
                raise ValueError(f"DQN checkpoint parameter {name!r} is non-finite")
            loaded_state[name] = torch.as_tensor(
                value,
                dtype=current_state[name].dtype,
                device=controller.device,
            )

        controller.online_network.load_state_dict(loaded_state)
        controller.target_network.load_state_dict(loaded_state)
        controller.target_network.eval()
        return controller
