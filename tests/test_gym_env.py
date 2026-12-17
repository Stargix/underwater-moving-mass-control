import numpy as np

from rov_gym_env import ROVTrajectoryEnv


def test_trajectory_env_actions_and_observation():
    trajectory = np.array(
        [
            [0.0, 0.0, 0.0, -3.0],
            [1.0, 0.5, 0.0, -3.0],
        ]
    )
    env = ROVTrajectoryEnv(trajectory, max_episode_steps=10)
    observation, info = env.reset(seed=0)

    assert observation.shape == (24,)
    assert env.action_space.shape == (3,)
    assert env.observation_space.shape == (24,)
    assert "distance_to_trajectory" in info

    next_observation, reward, terminated, truncated, step_info = env.step(
        np.zeros(3, dtype=np.float32)
    )

    assert next_observation.shape == (24,)
    assert np.isfinite(reward)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert "failure" in step_info


def test_trajectory_distance_diagnostics_use_projection_and_endpoint():
    trajectory = np.array(
        [
            [0.0, 0.0, 0.0, -3.0],
            [1.0, 1.0, 0.0, -3.0],
        ]
    )
    env = ROVTrajectoryEnv(trajectory, max_episode_steps=5, success_radius=1e-12)
    distance_to_path, distance_to_endpoint = env._trajectory_distances(
        np.array([0.5, 1.0, -3.0])
    )
    np.testing.assert_allclose(distance_to_path, 1.0)
    np.testing.assert_allclose(distance_to_endpoint, np.sqrt(1.25))


def test_tracking_reward_uses_observation_and_previous_action():
    observation = np.zeros(24, dtype=np.float32)
    observation[0:3] = [0.08, -0.04, 0.04]
    observation[6:10] = [1.0, 0.0, 0.0, 0.0]
    observation[15:18] = [0.0, 0.0, 0.0]
    observation[18:21] = [0.05, 0.0, 0.0]
    action = np.array([0.1, -0.2, 0.3])
    observation[21:24] = np.zeros(3)

    reward = ROVTrajectoryEnv._tracking_reward(
        observation,
        action,
    )

    np.testing.assert_allclose(reward, -6.5014)
    observation[21:24] = action
    reward_with_matching_previous_action = ROVTrajectoryEnv._tracking_reward(
        observation,
        action,
    )
    np.testing.assert_allclose(
        reward_with_matching_previous_action - reward,
        0.0014,
        atol=1e-7,
    )


def test_tracking_reward_wraps_heading_error():
    observation = np.zeros(24, dtype=np.float32)
    yaw = np.deg2rad(-170.0)
    target_heading = np.deg2rad(170.0)
    observation[6:10] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    observation[18:21] = [np.cos(target_heading), np.sin(target_heading), 0.0]
    observation[3:6] = observation[18:21]

    reward = ROVTrajectoryEnv._tracking_reward(
        observation,
        np.zeros(3),
    )

    expected_heading_error = np.deg2rad(20.0) / np.deg2rad(15.0)
    np.testing.assert_allclose(
        reward,
        -0.2 * expected_heading_error**2,
        atol=1e-6,
    )


def test_environment_tracks_previous_action_for_smoothness_reward():
    trajectory = np.array(
        [
            [0.0, 0.0, 0.0, -3.0],
            [1.0, 1.0, 0.0, -3.0],
        ]
    )
    env = ROVTrajectoryEnv(trajectory, max_episode_steps=5)
    observation, _ = env.reset(seed=0)
    np.testing.assert_array_equal(observation[21:24], np.zeros(3))
    action = np.array([0.1, -0.2, 0.3], dtype=np.float32)

    next_observation, _, _, _, _ = env.step(action)

    np.testing.assert_array_equal(env._previous_action, action)
    np.testing.assert_array_equal(next_observation[21:24], action)


def test_tabular_state_includes_speed_heading_and_previous_action():
    from rov_gym_env import QLearningController

    controller = QLearningController(action_granularity=3)
    observation = np.zeros(24, dtype=np.float32)
    observation[6] = 1.0
    observation[18] = 0.1
    observation[3] = 0.1
    baseline = controller.discretize_observation(observation)

    different_speed = observation.copy()
    different_speed[3] = 0.0
    different_heading = observation.copy()
    yaw = np.pi / 2
    different_heading[6:10] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    different_previous_action = observation.copy()
    different_previous_action[21] = 1.0

    assert len(baseline) == 10
    assert controller.discretize_observation(different_speed) != baseline
    assert controller.discretize_observation(different_heading) != baseline
    assert controller.discretize_observation(different_previous_action) != baseline
