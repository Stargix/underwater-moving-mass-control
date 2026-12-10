"""A small Gymnasium point-reaching environment for ``rov_mjlab``.

Install Gymnasium separately, then run this file from the repository root or
after installing the project package. Actions are normalized motor commands
and a normalized carriage target; observations contain simulator state and the
remaining position error.
"""

from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rov_mjlab.params import load_config
from rov_mjlab.scenarios import Command
from rov_mjlab.sim.cpu_backend import CpuROV


class ROVReachEnv(gym.Env):
    """Train a policy to move the ROV to a fixed world-frame position."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        config_path=None,
        goal_position=None,
        max_episode_steps=2000,
        success_radius=0.15,
    ):
        super().__init__()
        if max_episode_steps <= 0 or success_radius <= 0:
            raise ValueError("max_episode_steps and success_radius must be positive")

        if config_path is None:
            config_path = (
                Path(__file__).resolve().parents[2]
                / "configs"
                / "thibault_rov_provisional.yaml"
            )
        self.cfg = load_config(config_path)
        self.sim = CpuROV(self.cfg)
        default_goal = np.asarray(self.cfg.initial_position) + [0.5, 0.0, 0.0]
        self.goal = np.asarray(
            default_goal if goal_position is None else goal_position, dtype=np.float32
        )
        if self.goal.shape != (3,) or not np.isfinite(self.goal).all():
            raise ValueError("goal_position must be a finite world-frame three-vector")

        self.max_episode_steps = int(max_episode_steps)
        self.success_radius = float(success_radius)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        # position, linear velocity, roll/pitch/yaw, angular velocity,
        # rail position/velocity, and goal displacement
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(17,), dtype=np.float32
        )
        self._step_count = 0

    def _observation(self):
        state = self.sim.state()
        position = state["position_world_m"]
        return np.concatenate(
            [
                position,
                state["linear_velocity_world_m_s"],
                state["roll_pitch_yaw_rad"],
                state["angular_velocity_world_rad_s"],
                [state["rail_position_m"], state["rail_velocity_m_s"]],
                self.goal - position,
            ]
        ).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._step_count = 0
        self.sim.reset()
        distance = float(np.linalg.norm(self.goal - self.sim.position))
        return self._observation(), {"distance_to_goal": distance}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action):
            raise ValueError("action must be a finite three-vector in [-1, 1]")

        left, right, rail_normalized = action
        rail_position = self.cfg.rail_range[0] + (rail_normalized + 1) * 0.5 * (
            self.cfg.rail_range[1] - self.cfg.rail_range[0]
        )
        self._step_count += 1
        terminated = False
        failure = None
        previous = self.sim.snapshot()
        try:
            self.sim.step(
                Command(
                    left=float(left),
                    right=float(right),
                    rail_position=float(rail_position),
                )
            )
        except ValueError as exc:
            if "submerged operating domain" not in str(exc):
                raise
            terminated = True
            failure = "domain_exit"
        except FloatingPointError:
            self.sim.restore(previous)
            terminated = True
            failure = "numerical_failure"

        position = self.sim.position
        distance = float(np.linalg.norm(self.goal - position))
        success = failure is None and distance <= self.success_radius
        terminated = terminated or success
        truncated = self._step_count >= self.max_episode_steps and not terminated
        reward = -distance + (10.0 if success else 0.0)
        if failure is not None:
            reward -= 10.0

        return (
            self._observation(),
            float(reward),
            terminated,
            truncated,
            {"distance_to_goal": distance, "success": success, "failure": failure},
        )


class ROVTrajectoryEnv(ROVReachEnv):
    """Track a time-stamped XYZ trajectory; attitude has no target or reward."""

    def __init__(self, trajectory, config_path=None, max_episode_steps=None):
        trajectory = np.asarray(trajectory, dtype=np.float64)
        if (
            trajectory.ndim != 2
            or trajectory.shape[1] != 4
            or trajectory.shape[0] < 2
            or not np.isfinite(trajectory).all()
            or not np.isclose(trajectory[0, 0], 0.0)
            or not np.all(np.diff(trajectory[:, 0]) > 0)
        ):
            raise ValueError(
                "trajectory must be a finite Nx4 array [time_s, x_m, y_m, z_m], "
                "with at least two rows, starting at time zero and increasing"
            )
        if max_episode_steps is not None and max_episode_steps <= 0:
            raise ValueError("max_episode_steps must be positive")
        self.trajectory_times = trajectory[:, 0]
        self.trajectory_positions = trajectory[:, 1:]

        # The parent supplies config loading, simulator setup and action space.
        # This fixed goal is unused; trajectory tracking overrides its observation/reward.
        super().__init__(
            config_path=config_path,
            max_episode_steps=max_episode_steps or 2**31 - 1,
        )
        self.trajectory_duration = float(self.trajectory_times[-1])
        if max_episode_steps is None:
            self.max_episode_steps = int(
                np.ceil(self.trajectory_duration * self.cfg.control_hz)
            )

    def _target(self, time_s):
        time_s = float(np.clip(time_s, 0.0, self.trajectory_duration))
        position = np.array(
            [
                np.interp(time_s, self.trajectory_times, self.trajectory_positions[:, axis])
                for axis in range(3)
            ]
        )
        segment = min(
            np.searchsorted(self.trajectory_times, time_s, side="right") - 1,
            len(self.trajectory_times) - 2,
        )
        velocity = (
            self.trajectory_positions[segment + 1] - self.trajectory_positions[segment]
        ) / (self.trajectory_times[segment + 1] - self.trajectory_times[segment])
        if time_s >= self.trajectory_duration:
            velocity = np.zeros(3)
        return position, velocity

    def _observation(self):
        state = self.sim.state()
        position = state["position_world_m"]
        target, target_velocity = self._target(state["time_s"])
        return np.concatenate(
            [
                position,
                state["linear_velocity_world_m_s"],
                state["roll_pitch_yaw_rad"],
                state["angular_velocity_world_rad_s"],
                [state["rail_position_m"], state["rail_velocity_m_s"]],
                target - position,
                target_velocity,
            ]
        ).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        target, _ = self._target(0.0)
        distance = float(np.linalg.norm(target - self.sim.position))
        return self._observation(), {"distance_to_trajectory": distance}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action):
            raise ValueError("action must be a finite three-vector in [-1, 1]")

        left, right, rail_normalized = action
        rail_position = self.cfg.rail_range[0] + (rail_normalized + 1) * 0.5 * (
            self.cfg.rail_range[1] - self.cfg.rail_range[0]
        )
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
        except ValueError as exc:
            if "submerged operating domain" not in str(exc):
                raise
            failure = "domain_exit"
        except FloatingPointError:
            self.sim.restore(previous)
            failure = "numerical_failure"

        self._step_count += 1
        target, _ = self._target(self.sim.time)
        distance = float(np.linalg.norm(target - self.sim.position))
        terminated = failure is not None
        truncated = (
            not terminated
            and (
                self._step_count >= self.max_episode_steps
                or self.sim.time >= self.trajectory_duration
            )
        )
        reward = -distance - (10.0 if failure is not None else 0.0)
        return (
            self._observation(),
            float(reward),
            terminated,
            truncated,
            {"distance_to_trajectory": distance, "failure": failure},
        )


def view_policy(env, policy, *, seed=0, deterministic=True, realtime=True, port=8081):
    """Run one policy episode and display it in a browser using Viser.

    ``policy`` may be a callable mapping observations to actions, or a model
    with a Stable-Baselines-style ``predict(observation, deterministic=...)``.
    Open the printed local URL while the episode runs.
    """
    import time
    from collections import deque

    import viser

    from rov_mjlab.visuals import assembly_parts

    observation, _ = env.reset(seed=seed)
    state = env.sim.state()
    cfg = env.cfg
    server = viser.ViserServer(host="127.0.0.1", port=port)
    server.scene.set_up_direction("+z")
    server.scene.add_grid(
        "/world/floor",
        width=12,
        height=12,
        cell_size=1.0,
        plane="xy",
        position=(cfg.initial_position[0], cfg.initial_position[1], -cfg.pool_depth),
    )
    root = server.scene.add_frame("/rov", show_axes=False)
    for part in assembly_parts(cfg):
        server.scene.add_mesh_simple(
            f"/rov/{part.name}",
            part.mesh.vertices,
            part.mesh.faces,
            color=part.color,
            side="double",
            cast_shadow=False,
            receive_shadow=False,
        )
    if cfg.moving_mass:
        mass = server.scene.add_box(
            "/rov/moving_mass", dimensions=cfg.moving_dimensions, color=(242, 166, 39)
        )
    else:
        mass = None

    trajectory_points = getattr(env, "trajectory_positions", None)
    if trajectory_points is not None:
        server.scene.add_line_segments(
            "/world/target_trajectory",
            points=np.stack([trajectory_points[:-1], trajectory_points[1:]], axis=1),
            colors=(145, 145, 145),
            thickness=0.004,
        )
    trail_positions = deque(maxlen=1000)
    trail = server.scene.add_line_segments(
        "/world/actual_path",
        points=np.zeros((1, 2, 3)),
        colors=(42, 172, 207),
        thickness=0.004,
    )
    status = server.gui.add_markdown("Waiting for a browser connection…")

    def set_camera(client):
        client.camera.fov = np.deg2rad(55)
        client.camera.position = tuple(state["position_world_m"] + [1.2, -1.5, 1.0])
        client.camera.look_at = tuple(state["position_world_m"])

    @server.on_client_connect
    def _on_connect(client):
        set_camera(client)

    print(f"Policy viewer: http://127.0.0.1:{server.get_port()}", flush=True)
    print("Connect in a browser to watch the policy rollout; Ctrl+C stops it.", flush=True)

    total_reward = 0.0
    steps = 0
    try:
        while True:
            clients = server.get_clients()
            if not clients:
                time.sleep(0.05)
                continue

            started = time.perf_counter()
            if hasattr(policy, "predict"):
                action = policy.predict(observation, deterministic=deterministic)
                if isinstance(action, tuple):
                    action = action[0]
            else:
                action = policy(observation)
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            state = env.sim.state()
            position = state["position_world_m"]
            root.position = tuple(position)
            root.wxyz = tuple(state["quaternion_wxyz"])
            if mass is not None:
                mass.position = (state["rail_position_m"], 0, 0)
            trail_positions.append(position.copy())
            if len(trail_positions) > 1:
                trail.points = np.stack(
                    [np.asarray(trail_positions)[:-1], np.asarray(trail_positions)[1:]], axis=1
                )
            distance = info.get("distance_to_trajectory", info.get("distance_to_goal"))
            distance_text = "" if distance is None else f"\n\nPosition error: {distance:.3f} m"
            status.content = (
                f"**Policy rollout**\n\nTime: {state['time_s']:.2f} s"
                f"{distance_text}\n\nReward: {total_reward:.2f}"
            )
            if terminated or truncated:
                status.content += f"\n\nEpisode ended ({info.get('failure') or 'time limit'})."
                break
            if realtime:
                time.sleep(max(0.0, 1 / cfg.control_hz - (time.perf_counter() - started)))
        # Leave the final pose visible briefly before shutting down the viewer.
        time.sleep(2.0)
        return {"steps": steps, "episode_reward": total_reward, **info}
    except KeyboardInterrupt:
        return {"steps": steps, "episode_reward": total_reward, "interrupted": True}
    finally:
        server.stop()


if __name__ == "__main__":
    traj = np.array([[0.0, 0.5, 0.0, 0.0], 
                     [1.0, 1.0, 0.5, 0.0], 
                     [2.0, 1.5, 1.0, 0.0], 
                     [3.0, 2.0, 1.5, 0.0], 
                     [4.0, 2.5, 1.0, 0.0], 
                     [5.0, 3.0, 0.5, 0.0], 
                     [6.0, 3.5, 0.0, 0.0], 
                     [7.0, 4.0, -0.5, 0.0], 
                     [8.0, 4.5, -1.0, 0.0], 
                     [9.0, 5.0, -1.5, 0.0],
                     [10.0, 1.5, 0.0, 0.0]])
    env = ROVTrajectoryEnv(traj, config_path="configs/thibault_rov_provisional.yaml", max_episode_steps=1000)
    observation, info = env.reset(seed=0)
    print(f"observation shape: {observation.shape}; reset info: {info}")
    print(f"action space: {env.action_space}; observation space: {env.observation_space}")
    for step in range(10):
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)
        print(
            f"step {step}: action={action}, reward={reward}, "
            f"terminated={terminated}, truncated={truncated}, info={info}"
        )
        if terminated or truncated:
            break
    
    env.close()
