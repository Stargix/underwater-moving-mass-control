import numpy as np
import pytest

from rov_gym_env import ROVTrajectoryEnv
from rov_gym_env.controllers import (
    DQNController,
    ExpectedSarsaController,
    QLearningController,
    SarsaController,
    load_controller,
    save_controller,
)
from rov_gym_env.controllers.DQL import Deep_Q_Network, ExperienceBuffer
from rov_gym_env.test_gym_env import checkpoint_filename
from rov_mjlab.controllers.tabular_rl import TabularRLController
from rov_mjlab.params import load_config


def test_tabular_controllers_return_gym_actions():
    trajectory = np.array(
        [
            [0.0, 0.0, 0.0, -3.0],
            [2.0, 0.5, 0.0, -3.0],
        ]
    )
    env = ROVTrajectoryEnv(trajectory, max_episode_steps=5)
    observation, _ = env.reset(seed=0)

    for controller_type in (
        QLearningController,
        SarsaController,
        ExpectedSarsaController,
    ):
        controller = controller_type(epsilon=0.2)
        action = controller.act(observation, explore=True)
        assert action.shape == (3,)
        assert env.action_space.contains(action)

        next_observation, reward, terminated, truncated, _ = env.step(action)
        controller.update(
            observation,
            action,
            reward,
            next_observation,
            terminated,
            truncated,
        )


def test_action_granularity_creates_equal_values_per_dimension():
    controller = QLearningController(action_granularity=5)

    assert len(controller.actions) == 5 ** 3
    assert all(env_action.shape == (3,) for env_action in controller.actions)
    action_array = np.asarray(controller.actions)
    expected_values = np.linspace(-1.0, 1.0, 5)
    for dimension in range(3):
        assert np.array_equal(np.unique(action_array[:, dimension]), expected_values)


def test_tabular_controller_checkpoint_round_trip(tmp_path):
    observation = np.zeros(24, dtype=np.float32)

    for controller_type in (
        QLearningController,
        SarsaController,
        ExpectedSarsaController,
    ):
        controller = controller_type(action_granularity=2)
        state = controller.discretize_observation(observation)
        controller.values(state)[:] = np.arange(len(controller.actions))
        path = tmp_path / f"{controller_type.__name__}.npz"

        save_controller(controller, path)
        restored = load_controller(path)

        assert type(restored) is controller_type
        np.testing.assert_array_equal(restored.q[state], controller.q[state])
        np.testing.assert_array_equal(
            restored.greedy_action(observation),
            controller.greedy_action(observation),
        )


def test_tabular_policy_maps_gym_observation_and_actions_to_benchmark():
    class Policy:
        action_granularity = 3

        def greedy_action(self, observation):
            self.observations.append(observation)
            return np.array([-0.5, 0.25, 0.5], dtype=np.float32)

        def __init__(self):
            self.observations = []

    class Reference:
        def sample(self, time_s):
            self.sampled_time = time_s
            return np.array([4.0, 5.0, -3.0]), np.array([0.1, 0.2, 0.3])

    policy = Policy()
    reference = Reference()
    vehicle = load_config("configs/thibault_rov_provisional.yaml")
    controller = TabularRLController(policy, vehicle, "policy.npz")
    command = controller(
        {
            "time_s": 2.0,
            "position_world_m": np.array([1.0, 2.0, -3.0]),
            "linear_velocity_world_m_s": np.array([0.1, 0.2, 0.3]),
            "quaternion_wxyz": np.array([1.0, 0.0, 0.0, 0.0]),
            "angular_velocity_body_rad_s": np.array([0.4, 0.5, 0.6]),
            "rail_position_m": 0.01,
            "rail_velocity_m_s": None,
        },
        reference,
    )

    assert reference.sampled_time == 2.0
    np.testing.assert_allclose(
        policy.observations[0],
        [
            1.0, 2.0, -3.0,
            0.1, 0.2, 0.3,
            1.0, 0.0, 0.0, 0.0,
            0.4, 0.5, 0.6,
            0.01, 0.0,
            4.0, 5.0, -3.0,
            0.1, 0.2, 0.3,
            0.0, 0.0, 0.0,
        ],
    )
    assert command.left == -0.5
    assert command.right == 0.25
    np.testing.assert_allclose(command.rail_position, 0.035)
    np.testing.assert_array_equal(policy.observations[0][21:24], np.zeros(3))

    controller(
        {
            "time_s": 2.0,
            "position_world_m": np.array([1.0, 2.0, -3.0]),
            "linear_velocity_world_m_s": np.array([0.1, 0.2, 0.3]),
            "quaternion_wxyz": np.array([1.0, 0.0, 0.0, 0.0]),
            "angular_velocity_body_rad_s": np.array([0.4, 0.5, 0.6]),
            "rail_position_m": 0.01,
            "rail_velocity_m_s": None,
        },
        reference,
    )
    np.testing.assert_allclose(
        policy.observations[1][21:24],
        [-0.5, 0.25, 0.5],
    )


def test_continuous_policy_maps_ppo_actions_to_benchmark():
    class Policy:
        def __init__(self):
            self.observations = []

        def predict(self, observation, deterministic=False):
            assert deterministic
            self.observations.append(observation)
            return np.array([-0.3, 0.4, 0.5], dtype=np.float32), None

    policy = Policy()
    vehicle = load_config("configs/thibault_rov_provisional.yaml")

    class Reference:
        def sample(self, time_s):
            return np.zeros(3), np.zeros(3)

    reference = Reference()
    controller = TabularRLController(policy, vehicle, "ppo.zip")
    observation = {
        "time_s": 0.0,
        "position_world_m": np.array([0.0, 0.0, -3.0]),
        "linear_velocity_world_m_s": np.zeros(3),
        "quaternion_wxyz": np.array([1.0, 0.0, 0.0, 0.0]),
        "angular_velocity_body_rad_s": np.zeros(3),
        "rail_position_m": 0.0,
        "rail_velocity_m_s": 0.0,
    }

    command = controller(observation, reference)
    np.testing.assert_array_equal(policy.observations[0][21:24], np.zeros(3))
    np.testing.assert_allclose(command.left, -0.3)
    np.testing.assert_allclose(command.right, 0.4)
    low, high = vehicle.rail_range
    np.testing.assert_allclose(command.rail_position, low + 0.75 * (high - low))

    controller(observation, reference)
    np.testing.assert_allclose(
        policy.observations[1][21:24],
        [-0.3, 0.4, 0.5],
    )


def test_checkpoint_filename_identifies_training_configuration():
    filename = checkpoint_filename(
        "q-learning",
        50,
        5,
        alpha=0.2,
        gamma=0.9,
        epsilon=0.3,
        epsilon_decay=0.95,
        epsilon_min=0.01,
    )

    assert filename == (
        "q-learning_ep50_granularity5_alpha0.2_gamma0.9_epsilon0.3"
        "_decay0.95_min0.01.npz"
    )


def test_old_checkpoint_schema_is_rejected(tmp_path):
    path = tmp_path / "old-controller.npz"
    np.savez(path, format_version=np.asarray(1))

    with pytest.raises(ValueError, match="current state representation"):
        load_controller(path)


def test_dqn_replay_training_and_checkpoint_round_trip(tmp_path):
    import torch

    torch.manual_seed(0)
    controller = DQNController(
        epsilon=0.0,
        action_granularity=2,
        hidden_size=8,
        replay_capacity=4,
        batch_size=2,
        target_update_interval=1,
    )
    expected_device = "cuda" if torch.cuda.is_available() else "cpu"
    assert str(controller.device) == expected_device
    assert next(controller.online_network.parameters()).device.type == expected_device
    assert isinstance(controller.online_network, Deep_Q_Network)
    assert isinstance(controller.optimizer, torch.optim.RMSprop)
    assert isinstance(controller.replay_buffer, ExperienceBuffer)
    observation = np.zeros(24, dtype=np.float32)
    observation[6] = 1.0
    action = controller.greedy_action(observation)

    assert controller.update(
        observation,
        action,
        -1.0,
        observation,
        False,
        False,
    ) is None
    loss = controller.update(
        observation,
        action,
        -1.0,
        observation,
        True,
        False,
    )

    assert loss is not None and np.isfinite(loss)
    assert controller.training_steps == 1
    assert len(controller.replay_buffer) == 2
    for online, target in zip(
        controller.online_network.parameters(),
        controller.target_network.parameters(),
        strict=True,
    ):
        torch.testing.assert_close(online, target)

    path = tmp_path / "dqn.npz"
    save_controller(controller, path)
    restored = load_controller(path)

    assert isinstance(restored, DQNController)
    assert restored.hidden_size == 8
    assert str(restored.device) == expected_device
    assert next(restored.online_network.parameters()).device.type == expected_device
    np.testing.assert_array_equal(
        restored.greedy_action(observation),
        controller.greedy_action(observation),
    )
