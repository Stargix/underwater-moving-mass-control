"""Simple tabular reinforcement-learning controllers for the ROV Gym environment.

This module uses the discretization ideas from the Q-learning, SARSA and
expected-SARSA course example, while adapting them to a continuous ROV state.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from rov_gym_env.features import OBSERVATION_SIZE, tracking_errors


class DiscreteTabularRL(ABC):
    """Shared epsilon-greedy discretizer and Q-table."""

    STATE_SIZE = 10
    CHECKPOINT_VERSION = 2

    def __init__(
        self,
        alpha: float = 0.3,
        gamma: float = 0.95,
        epsilon: float = 0.2,
        epsilon_decay: float = 1.0,
        epsilon_min: float = 0.01,
        action_granularity: int = 3,
    ):
        if min(alpha, gamma, epsilon, epsilon_decay, epsilon_min) < 0:
            raise ValueError("Learning parameters must be nonnegative")
        if (
            isinstance(action_granularity, bool)
            or not isinstance(action_granularity, int)
            or action_granularity < 2
        ):
            raise ValueError("action_granularity must be an integer of at least 2")
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.epsilon_min = float(epsilon_min)
        self.action_granularity = action_granularity
        self.q = {}
        action_values = np.linspace(-1.0, 1.0, action_granularity)
        self.actions = [
            np.array([left, right, rail], dtype=np.float32)
            for left in action_values
            for right in action_values
            for rail in action_values
        ]
        self.rng = np.random.default_rng()

    def discretize_observation(self, observation):
        observation = np.asarray(observation, dtype=np.float32)
        if observation.shape != (OBSERVATION_SIZE,) or not np.isfinite(observation).all():
            raise ValueError(
                f"observation must be a finite {OBSERVATION_SIZE}-vector"
            )

        position_error, speed_error, heading_error = tracking_errors(observation)
        rail_position = float(np.clip(observation[13], -0.07, 0.07))
        rail_velocity = float(np.clip(observation[14], -0.2, 0.2))

        position_bins = tuple(
            int(np.digitize(value, (-0.50, -0.20, -0.05, 0.05, 0.20, 0.50)))
            for value in position_error
        )
        rail_position_bin = int(np.digitize(rail_position, (-0.04, -0.015, 0.015, 0.04)))
        rail_velocity_bin = int(np.digitize(rail_velocity, (-0.05, -0.01, 0.01, 0.05)))
        speed_error_bin = int(np.digitize(speed_error, (-2.0, -0.5, 0.5, 2.0)))
        heading_error_bin = int(np.digitize(heading_error, (-4.0, -1.0, 1.0, 4.0)))
        action_values = np.linspace(-1.0, 1.0, self.action_granularity)
        previous_action_bins = tuple(
            int(np.argmin(np.abs(action_values - value)))
            for value in observation[21:24]
        )
        return (
            position_bins
            + (
                rail_position_bin,
                rail_velocity_bin,
                speed_error_bin,
                heading_error_bin,
            )
            + previous_action_bins
        )

    def values(self, state):
        if state not in self.q:
            self.q[state] = np.zeros(len(self.actions), dtype=np.float64)
        return self.q[state]

    def epsilon_greedy(self, observation):
        state = self.discretize_observation(observation)
        if self.rng.random() < self.epsilon:
            index = int(self.rng.integers(len(self.actions)))
        else:
            index = int(np.argmax(self.values(state)))
        return index, state

    def greedy_action(self, observation):
        state = self.discretize_observation(observation)
        index = int(np.argmax(self.values(state)))
        return self.actions[index].copy()

    def act(self, observation, explore=True):
        index, _ = (
            self.epsilon_greedy(observation)
            if explore
            else (int(np.argmax(self.values(self.discretize_observation(observation)))), None)
        )
        return self.actions[index].copy()

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    @abstractmethod
    def update(self, observation, action, reward, next_observation, terminated, truncated):
        """Update the Q-table."""


class QLearningController(DiscreteTabularRL):
    """Off-policy Q-learning: update toward max(Q(next_state))."""

    def update(self, observation, action, reward, next_observation, terminated, truncated):
        state = self.discretize_observation(observation)
        next_state = self.discretize_observation(next_observation)
        action_index = int(np.argmin(np.linalg.norm(np.asarray(self.actions) - action, axis=1)))
        target = float(reward)
        if not terminated and not truncated:
            target += self.gamma * float(np.max(self.values(next_state)))
        self.values(state)[action_index] += self.alpha * (
            target - self.values(state)[action_index]
        )


class SarsaController(DiscreteTabularRL):
    """On-policy SARSA: update toward Q(next_state, next_action)."""

    def update(self, observation, action, reward, next_observation, terminated, truncated):
        state = self.discretize_observation(observation)
        next_state = self.discretize_observation(next_observation)
        action_index = int(np.argmin(np.linalg.norm(np.asarray(self.actions) - action, axis=1)))
        target = float(reward)
        if not terminated and not truncated:
            next_action_index, _ = self.epsilon_greedy(next_observation)
            target += self.gamma * self.values(next_state)[next_action_index]
        self.values(state)[action_index] += self.alpha * (
            target - self.values(state)[action_index]
        )


class ExpectedSarsaController(DiscreteTabularRL):
    """Expected-SARSA: update toward the epsilon-greedy expected next value."""

    def update(self, observation, action, reward, next_observation, terminated, truncated):
        state = self.discretize_observation(observation)
        next_state = self.discretize_observation(next_observation)
        action_index = int(np.argmin(np.linalg.norm(np.asarray(self.actions) - action, axis=1)))
        target = float(reward)
        if not terminated and not truncated:
            values = self.values(next_state)
            greedy_index = int(np.argmax(values))
            policy = np.full(len(values), self.epsilon / len(values), dtype=np.float64)
            policy[greedy_index] += 1.0 - self.epsilon
            target += self.gamma * float(policy @ values)
        self.values(state)[action_index] += self.alpha * (
            target - self.values(state)[action_index]
        )


CONTROLLER_TYPES = {
    controller_type.__name__: controller_type
    for controller_type in (
        QLearningController,
        SarsaController,
        ExpectedSarsaController,
    )
}


def save_controller(controller: DiscreteTabularRL, path: str | Path) -> None:
    """Save a tabular controller checkpoint without Python object serialization."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    states = np.asarray(list(controller.q), dtype=np.int64).reshape(
        -1, controller.STATE_SIZE
    )
    q_values = (
        np.stack(list(controller.q.values()))
        if controller.q
        else np.empty((0, len(controller.actions)), dtype=np.float64)
    )
    with path.open("wb") as checkpoint:
        np.savez_compressed(
            checkpoint,
            format_version=np.asarray(controller.CHECKPOINT_VERSION),
            algorithm=np.asarray(type(controller).__name__),
            alpha=np.asarray(controller.alpha),
            gamma=np.asarray(controller.gamma),
            epsilon=np.asarray(controller.epsilon),
            epsilon_decay=np.asarray(controller.epsilon_decay),
            epsilon_min=np.asarray(controller.epsilon_min),
            action_granularity=np.asarray(controller.action_granularity),
            states=states,
            q_values=q_values,
        )


def load_controller(path: str | Path) -> DiscreteTabularRL:
    """Load a tabular controller checkpoint created by :func:`save_controller`."""
    with np.load(path, allow_pickle=False) as checkpoint:
        if int(checkpoint["format_version"].item()) != DiscreteTabularRL.CHECKPOINT_VERSION:
            raise ValueError(
                "Unsupported controller checkpoint version; retrain with the current state representation"
            )
        algorithm = str(checkpoint["algorithm"].item())
        controller_type = CONTROLLER_TYPES.get(algorithm)
        if controller_type is None:
            raise ValueError(f"Unknown controller algorithm in checkpoint: {algorithm!r}")

        controller = controller_type(
            alpha=float(checkpoint["alpha"].item()),
            gamma=float(checkpoint["gamma"].item()),
            epsilon=float(checkpoint["epsilon"].item()),
            epsilon_decay=float(checkpoint["epsilon_decay"].item()),
            epsilon_min=float(checkpoint["epsilon_min"].item()),
            action_granularity=int(checkpoint["action_granularity"].item()),
        )
        states = checkpoint["states"]
        q_values = checkpoint["q_values"]
        expected_shape = (len(states), len(controller.actions))
        if (
            states.ndim != 2
            or states.shape[1] != controller.STATE_SIZE
            or q_values.shape != expected_shape
        ):
            raise ValueError("Invalid state or Q-value shape in controller checkpoint")
        if not np.isfinite(q_values).all():
            raise ValueError("Controller checkpoint contains non-finite Q-values")
        controller.q = {
            tuple(int(value) for value in state): values.copy()
            for state, values in zip(states, q_values)
        }
        return controller
