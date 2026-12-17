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

    assert observation.shape == (21,)
    assert env.action_space.shape == (3,)
    assert env.observation_space.shape == (21,)
    assert "distance_to_trajectory" in info

    next_observation, reward, terminated, truncated, step_info = env.step(
        np.zeros(3, dtype=np.float32)
    )

    assert next_observation.shape == (21,)
    assert np.isfinite(reward)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert "failure" in step_info


def test_reward_uses_path_projection_and_endpoint_distance():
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

    env.reset(seed=0)
    _, reward, terminated, truncated, info = env.step(np.zeros(3, dtype=np.float32))

    assert not terminated
    assert not truncated
    np.testing.assert_allclose(
        reward, -(info["distance_to_path"] + info["distance_to_endpoint"])
    )
