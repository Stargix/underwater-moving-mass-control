"""A small Gymnasium environment for controlling the MuJoCo ROV."""

from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from scipy.spatial.transform import Rotation

from rov_gym_env.features import OBSERVATION_SIZE, tracking_errors
from rov_mjlab.params import load_config
from rov_mjlab.references import StraightDepthManeuver
from rov_mjlab.scenarios import Command
from rov_mjlab.sim.cpu_backend import CpuROV


class ArrayTrajectory:
    """Minimal position/velocity interpolation for Nx4 trajectory arrays."""

    def __init__(self, trajectory):
        trajectory = np.asarray(trajectory, dtype=np.float64)
        if (
            trajectory.ndim != 2
            or trajectory.shape[1] != 4
            or trajectory.shape[0] < 2
            or not np.all(np.isfinite(trajectory))
            or not np.isclose(trajectory[0, 0], 0.0)
            or np.any(np.diff(trajectory[:, 0]) <= 0)
        ):
            raise ValueError(
                "trajectory must be Nx4 [time_s, x_m, y_m, z_m], "
                "start at time zero, and have increasing times"
            )
        self.times = trajectory[:, 0]
        self.positions = trajectory[:, 1:]
        self.duration_s = float(self.times[-1])

    def sample(self, time_s):
        time_s = float(np.clip(time_s, 0.0, self.duration_s))
        position = np.array(
            [
                np.interp(time_s, self.times, self.positions[:, axis])
                for axis in range(3)
            ],
            dtype=np.float64,
        )
        index = min(
            np.searchsorted(self.times, time_s, side="right") - 1,
            len(self.times) - 2,
        )
        index = max(index, 0)
        velocity = (
            self.positions[index + 1] - self.positions[index]
        ) / (self.times[index + 1] - self.times[index])
        if time_s >= self.duration_s:
            velocity = np.zeros(3)
        return position, velocity


class ROVTrajectoryEnv(gym.Env):
    """Follow a time-indexed reference with the ROV's physical actuators."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        reference=None,
        trajectory=None,
        config_path=None,
        max_episode_steps=None,
        success_radius=0.15,
    ):
        super().__init__()

        if reference is not None and not hasattr(reference, "sample"):
            if isinstance(reference, np.ndarray):
                if trajectory is not None:
                    raise ValueError("Pass either reference or trajectory, not both")
                trajectory = reference
                reference = None
        if reference is not None and trajectory is not None:
            raise ValueError("Pass either reference or trajectory, not both")
        if trajectory is not None:
            reference = ArrayTrajectory(trajectory)
        elif reference is None:
            reference = StraightDepthManeuver()

        if not hasattr(reference, "sample"):
            raise ValueError("reference must provide sample(time_s)")
        if success_radius <= 0:
            raise ValueError("success_radius must be positive")

        if config_path is None:
            config_path = (
                Path(__file__).resolve().parents[2]
                / "configs"
                / "thibault_rov_provisional.yaml"
            )

        self.reference = reference
        self.cfg = load_config(config_path)
        self.sim = CpuROV(self.cfg)
        self.success_radius = float(success_radius)

        if hasattr(reference, "duration_s"):
            duration = float(reference.duration_s)
        else:
            duration = 30.0
        if duration <= 0:
            raise ValueError("reference duration must be positive")

        if max_episode_steps is not None and max_episode_steps <= 0:
            raise ValueError("max_episode_steps must be positive")
        self.max_episode_steps = int(
            max_episode_steps
            if max_episode_steps is not None
            else np.ceil(duration * self.cfg.control_hz)
        )
        self.reference_duration_s = duration
        self._step_count = 0

        if isinstance(reference, ArrayTrajectory):
            trajectory_points = reference.positions
        else:
            sample_count = max(1, int(np.ceil(duration * self.cfg.control_hz)))
            sample_times = np.linspace(0.0, duration, sample_count + 1)
            trajectory_points = np.stack(
                [reference.sample(time_s)[0] for time_s in sample_times]
            )
        self._path_segment_starts = trajectory_points[:-1]
        self._path_segment_vectors = np.diff(trajectory_points, axis=0)
        self._path_segment_lengths_squared = np.einsum(
            "ij,ij->i", self._path_segment_vectors, self._path_segment_vectors
        )
        self._trajectory_end = trajectory_points[-1]
        self._previous_action = np.zeros(3, dtype=np.float32)

        # One normalized command in [-1, 1]:
        # [left thruster, right thruster, normalized rail target].
        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)

        # 24 values:
        # position(3), world velocity(3), attitude quaternion(4),
        # body angular velocity(3), rail position/velocity(2),
        # target position/velocity(6), previous action(3).
        self.observation_space = spaces.Box(
            -np.inf,
            np.inf,
            shape=(OBSERVATION_SIZE,),
            dtype=np.float32,
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._step_count = 0
        self.sim.reset()
        self._previous_action.fill(0.0)
        target, target_velocity = self.reference.sample(0.0)
        target = np.asarray(target, dtype=np.float64)
        target_velocity = np.asarray(target_velocity, dtype=np.float64)
        distance = float(np.linalg.norm(target - self.sim.position))
        distance_to_path, distance_to_endpoint = self._trajectory_distances(
            self.sim.position
        )
        return self._observation(), {
            "distance_to_trajectory": distance,
            "distance_to_path": distance_to_path,
            "distance_to_endpoint": distance_to_endpoint,
            "target_position": target,
            "target_velocity": target_velocity,
        }

    def _target(self):
        target, target_velocity = self.reference.sample(self.sim.time)
        return np.asarray(target, dtype=np.float64), np.asarray(
            target_velocity, dtype=np.float64
        )

    def _trajectory_distances(self, position):
        position = np.asarray(position, dtype=np.float64)
        offsets = position - self._path_segment_starts
        fractions = np.einsum("ij,ij->i", offsets, self._path_segment_vectors)
        fractions = np.divide(
            fractions,
            self._path_segment_lengths_squared,
            out=np.zeros_like(fractions),
            where=self._path_segment_lengths_squared > 0,
        )
        np.clip(fractions, 0.0, 1.0, out=fractions)
        projections = (
            self._path_segment_starts
            + fractions[:, np.newaxis] * self._path_segment_vectors
        )
        distance_to_path = float(np.min(np.linalg.norm(position - projections, axis=1)))
        distance_to_endpoint = float(np.linalg.norm(position - self._trajectory_end))
        return distance_to_path, distance_to_endpoint

    @staticmethod
    def _tracking_reward(
        observation: np.ndarray,
        action: np.ndarray,
    ) -> float:
        position_error, error_speed, error_heading = tracking_errors(observation)
        position_error = position_error / 0.04
        action_change = action - observation[21:24]
        return float(
            -np.dot(position_error, position_error)
            - 0.5 * error_speed**2
            - 0.2 * error_heading**2
            - 0.01 * np.dot(action_change, action_change)
        )

    def _observation(self):
        state = self.sim.state()
        position = np.asarray(state["position_world_m"], dtype=np.float64)
        world_velocity = np.asarray(
            state["linear_velocity_world_m_s"], dtype=np.float64
        )
        quaternion = np.asarray(state["quaternion_wxyz"], dtype=np.float64)
        world_angular_velocity = np.asarray(
            state["angular_velocity_world_rad_s"], dtype=np.float64
        )
        body_angular_velocity = Rotation.from_quat(
            quaternion[[1, 2, 3, 0]]
        ).inv().apply(world_angular_velocity)
        target, target_velocity = self._target()

        return np.concatenate(
            [
                position,
                world_velocity,
                quaternion,
                body_angular_velocity,
                [
                    state["rail_position_m"],
                    state["rail_velocity_m_s"],
                ],
                target,
                target_velocity,
                self._previous_action,
            ]
        ).astype(np.float32)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (3,) or not np.isfinite(action).all():
            raise ValueError("action must be a finite three-vector")
        if not self.action_space.contains(action):
            raise ValueError("action must be in [-1, 1]")

        left, right, rail_normalized = action
        low, high = self.cfg.rail_range
        rail_position = low + (float(rail_normalized) + 1.0) * 0.5 * (high - low)
        self._step_count += 1

        previous = self.sim.snapshot()
        failure = None
        try:
            self.sim.step(
                Command(
                    left=float(left),
                    right=float(right),
                    rail_position=float(rail_position),
                )
            )
        except FloatingPointError as exc:
            self.sim.restore(previous)
            failure = f"numerical_failure: {exc}"
        except ValueError as exc:
            if "submerged operating domain" not in str(exc):
                raise
            failure = f"domain_exit: {exc}"

        target, _ = self._target()
        position_error = target - self.sim.position
        distance = float(np.linalg.norm(position_error))
        distance_to_path, distance_to_endpoint = self._trajectory_distances(
            self.sim.position
        )

        success = failure is None and distance <= self.success_radius
        terminated = failure is not None
        truncated = (
            not terminated
            and (
                self._step_count >= self.max_episode_steps
                or self.sim.time >= self.reference_duration_s
            )
        )

        reward_observation = self._observation()
        reward = self._tracking_reward(
            reward_observation,
            action,
        )
        self._previous_action = action.copy()
        observation = self._observation()
        info = {
            "distance_to_trajectory": distance,
            "distance_to_path": distance_to_path,
            "distance_to_endpoint": distance_to_endpoint,
            "success": success,
            "failure": failure,
            "time_s": float(self.sim.time),
        }
        return (
            observation,
            float(reward),
            terminated,
            truncated,
            info,
        )


view_policy = None

