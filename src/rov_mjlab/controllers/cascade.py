"""A causal cascade baseline for the two-thruster moving-mass ROV."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from ..marine.thrusters import allocation_matrix, invert_force, target_force
from ..params import ROVCfg
from ..scenarios import Command


@dataclass(frozen=True)
class CascadeGains:
    """Starting gains in SI units; these are tuning values, not identified gains."""

    position_forward_s_inv: float = 0.35
    position_depth_s_inv: float = 0.40
    lookahead_m: float = 0.25
    max_forward_speed_m_s: float = 0.22
    max_vertical_speed_m_s: float = 0.04
    forward_speed_kp_n_per_m_s: float = 12.0
    forward_speed_ki_n_per_m: float = 2.0
    yaw_kp_nm_per_rad: float = 1.60
    yaw_ki_nm_per_rad_s: float = 0.04
    yaw_kd_nm_s_per_rad: float = 0.25
    vertical_speed_pitch_gain_rad_s_per_m: float = 5.56
    pitch_speed_blend_m_s: float = 0.10
    pitch_kp_m_per_rad: float = 0.20
    pitch_ki_m_per_rad_s: float = 0.01
    pitch_kd_m_s_per_rad: float = 0.04
    pitch_preview_s: float = 0.50
    surge_tracking_time_s: float = 0.25
    yaw_tracking_time_s: float = 0.25
    pitch_tracking_time_s: float = 0.50
    rail_reserve_m: float = 0.005
    max_measurement_age_s: float = 0.16

    def __post_init__(self):
        values = np.asarray(list(asdict(self).values()), dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Cascade gains and limits must be finite")
        if min(
            self.lookahead_m,
            self.max_forward_speed_m_s,
            self.max_vertical_speed_m_s,
            self.pitch_speed_blend_m_s,
            self.surge_tracking_time_s,
            self.yaw_tracking_time_s,
            self.pitch_tracking_time_s,
            self.max_measurement_age_s,
        ) <= 0:
            raise ValueError("Cascade limits and tracking times must be positive")
        if min(
            self.position_forward_s_inv,
            self.position_depth_s_inv,
            self.forward_speed_kp_n_per_m_s,
            self.forward_speed_ki_n_per_m,
            self.yaw_kp_nm_per_rad,
            self.yaw_ki_nm_per_rad_s,
            self.yaw_kd_nm_s_per_rad,
            self.vertical_speed_pitch_gain_rad_s_per_m,
            self.pitch_kp_m_per_rad,
            self.pitch_ki_m_per_rad_s,
            self.pitch_kd_m_s_per_rad,
            self.pitch_preview_s,
            self.rail_reserve_m,
        ) < 0:
            raise ValueError("Cascade gains and reserves must be nonnegative")


def cascade_vertical_006(vehicle):
    """Development candidate with a 6 cm/s vertical guidance limit."""
    return CascadeController(vehicle, CascadeGains(max_vertical_speed_m_s=0.06))


def cascade_vertical_008(vehicle):
    """Development candidate with an 8 cm/s vertical guidance limit."""
    return CascadeController(vehicle, CascadeGains(max_vertical_speed_m_s=0.08))


def cascade_full_rail(vehicle):
    """Development candidate using the full configured rail stroke."""
    return CascadeController(vehicle, CascadeGains(rail_reserve_m=0.0))


def cascade_full_rail_preview_15(vehicle):
    return CascadeController(vehicle, CascadeGains(rail_reserve_m=0.0, pitch_preview_s=1.5))


def cascade_full_rail_preview_30(vehicle):
    return CascadeController(vehicle, CascadeGains(rail_reserve_m=0.0, pitch_preview_s=3.0))


class CascadeController:
    """Position/velocity guidance, pitch/heading feedback, and bounded allocation.

    The controller receives only the measurement dictionary and a time-indexed
    reference. It does not read simulator state, current, disturbances, or actual
    thrust. Its model-based feedforward is a planar quasi-steady screening model;
    the integrators and feedback loops compensate for its remaining error.
    """

    def __init__(self, vehicle: ROVCfg, gains: CascadeGains | None = None):
        self.vehicle = vehicle
        self.gains = gains or CascadeGains()
        self.dt = 1.0 / vehicle.control_hz
        self._allocation = allocation_matrix(vehicle)
        if vehicle.moving_mass <= 0 or len(vehicle.thrusters) != 2:
            raise ValueError("CascadeController requires a moving mass and exactly two thrusters")
        self._force_yaw_matrix = self._allocation[np.ix_([0, 5], [0, 1])]
        if abs(np.linalg.det(self._force_yaw_matrix)) < 1e-9:
            raise ValueError("The two thrusters must independently produce surge and yaw")
        axial = self._allocation[0]
        if np.any(axial <= 0) or not np.allclose(self._allocation[1], 0, atol=1e-9):
            raise ValueError("CascadeController currently requires parallel forward thrusters")
        force_endpoints = target_force(np.array([-1.0, 1.0]), vehicle)
        self.force_limits_n = (float(np.min(force_endpoints)), float(np.max(force_endpoints)))
        self.max_pitch_rad = self._pitch_limit()
        self._surge_integral_n = 0.0
        self._yaw_integral_nm = 0.0
        self._pitch_integral_m = 0.0
        self._last_yaw_reference = vehicle.initial_yaw
        self.last_diagnostics: dict[str, float | bool] = {}

    @property
    def parameters(self) -> dict[str, float]:
        return asdict(self.gains)

    def reset(self) -> None:
        """Reset controller memory between trials."""
        self._surge_integral_n = 0.0
        self._yaw_integral_nm = 0.0
        self._pitch_integral_m = 0.0
        self._last_yaw_reference = self.vehicle.initial_yaw
        self.last_diagnostics = {}

    @staticmethod
    def _wrap(angle: float) -> float:
        return float((angle + np.pi) % (2 * np.pi) - np.pi)

    def _pitch_limit(self) -> float:
        cfg, gains = self.vehicle, self.gains
        if abs(cfg.buoyancy_center[2]) < 1e-9:
            return np.deg2rad(10.0)
        allowed = max(abs(cfg.rail_range[0]), abs(cfg.rail_range[1])) - gains.rail_reserve_m
        if allowed <= 0:
            raise ValueError("Rail reserve leaves no usable moving-mass travel")
        buoyancy_n = cfg.water_density * cfg.volume * cfg.gravity
        return float(
            np.arctan(allowed * cfg.moving_mass * cfg.gravity /
                      (buoyancy_n * abs(cfg.buoyancy_center[2])))
        )

    def _trim_position(self, pitch_rad: float) -> float:
        cfg = self.vehicle
        buoyancy_n = cfg.water_density * cfg.volume * cfg.gravity
        moment_per_sine = buoyancy_n * cfg.buoyancy_center[2]
        return float(
            moment_per_sine * np.tan(pitch_rad) /
            (cfg.moving_mass * cfg.gravity)
        )

    def _planar_force(self, speed_m_s: float, vertical_speed_m_s: float,
                      accel_m_s2: np.ndarray, pitch_rad: float) -> np.ndarray:
        """Body-x/z inverse dynamics with diagonal mass and Fossen drag terms."""
        c, s = np.cos(pitch_rad), np.sin(pitch_rad)
        body_to_world = np.array([[c, s], [-s, c]])
        world_velocity = np.array([speed_m_s, vertical_speed_m_s])
        world_accel = np.asarray(accel_m_s2, dtype=float)
        velocity_body = body_to_world.T @ world_velocity
        accel_body = body_to_world.T @ world_accel
        axes = np.array([0, 2])
        effective_mass = self.vehicle.mass + np.asarray(self.vehicle.added_mass)[axes]
        linear = np.asarray(self.vehicle.drag_linear_v)[axes]
        quadratic = np.asarray(self.vehicle.drag_quadratic_v)[axes]
        damping = linear * velocity_body + quadratic * np.abs(velocity_body) * velocity_body
        net_buoyancy = (
            self.vehicle.water_density * self.vehicle.volume - self.vehicle.mass
        ) * self.vehicle.gravity
        restoring_body = body_to_world.T @ np.array([0.0, net_buoyancy])
        return effective_mass * accel_body + damping - restoring_body

    def _pitch_feedforward(self, reference, time_s: float, yaw_ref: float,
                           previous_pitch: float) -> tuple[float, np.ndarray, bool]:
        gains = self.gains
        future_t = time_s + gains.pitch_preview_s
        if hasattr(reference, "duration_s"):
            future_t = min(future_t, float(reference.duration_s))
        _, future_velocity = reference.sample(future_t)
        acceleration = (
            reference.acceleration(future_t)
            if hasattr(reference, "acceleration")
            else np.zeros(3)
        )
        tangent = np.array([np.cos(yaw_ref), np.sin(yaw_ref)])
        forward_speed = float(np.dot(future_velocity[:2], tangent))
        forward_accel = float(np.dot(acceleration[:2], tangent))
        vertical_speed = float(future_velocity[2])
        vertical_accel = float(acceleration[2])

        def residual(pitch):
            force = self._planar_force(
                forward_speed,
                vertical_speed,
                np.array([forward_accel, vertical_accel]),
                pitch,
            )
            return float(force[1]), force

        grid = np.linspace(-self.max_pitch_rad, self.max_pitch_rad, 257)
        sin_pitch, cos_pitch = np.sin(grid), np.cos(grid)
        vertical_velocity_body = sin_pitch * forward_speed + cos_pitch * vertical_speed
        vertical_accel_body = sin_pitch * forward_accel + cos_pitch * vertical_accel
        mass_z = self.vehicle.mass + self.vehicle.added_mass[2]
        net_buoyancy = (
            self.vehicle.water_density * self.vehicle.volume - self.vehicle.mass
        ) * self.vehicle.gravity
        values = (
            mass_z * vertical_accel_body
            + self.vehicle.drag_linear_v[2] * vertical_velocity_body
            + self.vehicle.drag_quadratic_v[2] * np.abs(vertical_velocity_body) * vertical_velocity_body
            - cos_pitch * net_buoyancy
        )
        roots: list[float] = []
        for index in range(len(grid) - 1):
            low, high = float(grid[index]), float(grid[index + 1])
            f_low, f_high = values[index], values[index + 1]
            if abs(f_low) < 1e-8:
                roots.append(low)
            elif f_low * f_high < 0:
                for _ in range(40):
                    mid = 0.5 * (low + high)
                    f_mid = residual(mid)[0]
                    if f_low * f_mid <= 0:
                        high, f_high = mid, f_mid
                    else:
                        low, f_low = mid, f_mid
                roots.append(0.5 * (low + high))
        feasible = bool(roots)
        if roots:
            pitch = min(roots, key=lambda value: abs(value - previous_pitch))
        else:
            residual_magnitudes = np.abs(values)
            best_residual = float(np.min(residual_magnitudes))
            candidates = np.flatnonzero(residual_magnitudes <= best_residual + 1e-8)
            best_index = min(candidates, key=lambda index: abs(grid[index] - previous_pitch))
            pitch = float(grid[best_index])
        _, required_force = residual(pitch)
        required_force[0] = np.clip(
            required_force[0],
            2 * self.force_limits_n[0],
            2 * self.force_limits_n[1],
        )
        return float(pitch), required_force, feasible

    def _allocate(self, surge_n: float, yaw_nm: float):
        """Prioritize surge, then clip yaw to the exact two-motor force box."""
        inverse = np.linalg.inv(self._force_yaw_matrix)
        lo, hi = self.force_limits_n
        axial = self._allocation[0]
        surge_min = float(np.sum(np.where(axial >= 0, axial * lo, axial * hi)))
        surge_max = float(np.sum(np.where(axial >= 0, axial * hi, axial * lo)))
        surge = float(np.clip(surge_n, surge_min, surge_max))
        yaw_low, yaw_high = -np.inf, np.inf
        for row in inverse:
            alpha, beta = float(row[0]), float(row[1])
            offset = alpha * surge
            if abs(beta) < 1e-12:
                if not lo - 1e-9 <= offset <= hi + 1e-9:
                    raise RuntimeError("Surge allocation unexpectedly violates motor limits")
                continue
            first, second = (lo - offset) / beta, (hi - offset) / beta
            yaw_low = max(yaw_low, min(first, second))
            yaw_high = min(yaw_high, max(first, second))
        yaw = float(np.clip(yaw_nm, yaw_low, yaw_high))
        motor_forces = inverse @ np.array([surge, yaw])
        motor_forces = np.clip(motor_forces, lo, hi)
        achieved = self._force_yaw_matrix @ motor_forces
        motor_commands = invert_force(motor_forces, self.vehicle)
        return motor_commands, motor_forces, achieved

    def _safe_hold(self, observation: dict) -> Command:
        self._surge_integral_n = 0.0
        self._yaw_integral_nm = 0.0
        self._pitch_integral_m = 0.0
        rail = observation.get("rail_position_m")
        if rail is None or not np.isfinite(rail):
            rail = 0.0
        rail = float(np.clip(rail, *self.vehicle.rail_range))
        self.last_diagnostics = {
            "time_s": float(observation.get("time_s", 0.0)),
            "safe_hold": True,
            "rail_command_m": rail,
        }
        return Command(0.0, 0.0, rail)

    def __call__(self, observation: dict, reference) -> Command:
        cfg, gains = self.vehicle, self.gains
        required = (
            "position_world_m", "quaternion_wxyz", "angular_velocity_body_rad_s",
            "rail_position_m", "position_age_s", "attitude_age_s", "encoder_age_s",
        )
        if any(key not in observation or observation[key] is None for key in required):
            return self._safe_hold(observation)
        ages = [observation[key] for key in
                ("position_age_s", "attitude_age_s", "encoder_age_s")]
        if not np.isfinite(ages).all() or max(ages) > gains.max_measurement_age_s:
            return self._safe_hold(observation)

        time_s = float(observation["time_s"])
        position = np.asarray(observation["position_world_m"], dtype=float)
        quaternion = np.asarray(observation["quaternion_wxyz"], dtype=float)
        omega_body = np.asarray(observation["angular_velocity_body_rad_s"], dtype=float)
        velocity_world = observation.get("linear_velocity_world_m_s")
        velocity_world = (
            np.zeros(3) if velocity_world is None
            else np.asarray(velocity_world, dtype=float)
        )
        if (
            position.shape != (3,) or quaternion.shape != (4,) or omega_body.shape != (3,)
            or velocity_world.shape != (3,)
            or not np.isfinite(np.r_[position, quaternion, omega_body, velocity_world]).all()
            or not np.isclose(np.linalg.norm(quaternion), 1.0, atol=1e-3)
        ):
            return self._safe_hold(observation)

        attitude = Rotation.from_quat(quaternion[[1, 2, 3, 0]])
        roll_rad, pitch_rad, yaw_rad = attitude.as_euler("xyz")
        del roll_rad
        target_position, target_velocity = reference.sample(time_s)
        target_acceleration = (
            reference.acceleration(time_s)
            if hasattr(reference, "acceleration") else np.zeros(3)
        )
        horizontal_speed = float(np.linalg.norm(target_velocity[:2]))
        if horizontal_speed > 1e-4:
            path_yaw = float(np.arctan2(target_velocity[1], target_velocity[0]))
            path_yaw_rate = float(
                (target_velocity[0] * target_acceleration[1]
                 - target_velocity[1] * target_acceleration[0])
                / max(horizontal_speed**2, 1e-8)
            )
            self._last_yaw_reference = path_yaw
        else:
            path_yaw = self._last_yaw_reference
            path_yaw_rate = 0.0
        tangent = np.array([np.cos(path_yaw), np.sin(path_yaw)])
        normal = np.array([-np.sin(path_yaw), np.cos(path_yaw)])
        cross_track_error = float(np.dot(position[:2] - target_position[:2], normal))
        yaw_command = self._wrap(
            path_yaw - np.arctan2(cross_track_error, gains.lookahead_m)
        )
        along_error = float(np.dot(target_position[:2] - position[:2], tangent))
        forward_speed_ref = float(np.dot(target_velocity[:2], tangent))
        forward_speed_command = float(np.clip(
            forward_speed_ref + gains.position_forward_s_inv * along_error,
            0.0,
            gains.max_forward_speed_m_s,
        ))
        depth_error = float(target_position[2] - position[2])
        vertical_speed_command = float(np.clip(
            target_velocity[2] + gains.position_depth_s_inv * depth_error,
            -gains.max_vertical_speed_m_s,
            gains.max_vertical_speed_m_s,
        ))

        pitch_ff, planar_force_ff, pitch_root_feasible = self._pitch_feedforward(
            reference, time_s, path_yaw, pitch_rad
        )
        body_velocity = attitude.inv().apply(velocity_world)
        vertical_error = vertical_speed_command - float(velocity_world[2])
        speed_blend = float(np.clip(
            abs(body_velocity[0]) / gains.pitch_speed_blend_m_s, 0.0, 1.0
        ))
        pitch_command = float(np.clip(
            pitch_ff - gains.vertical_speed_pitch_gain_rad_s_per_m * speed_blend * vertical_error,
            -self.max_pitch_rad,
            self.max_pitch_rad,
        ))
        rail_trim = self._trim_position(pitch_command)
        pitch_error = pitch_command - float(pitch_rad)
        rail_unclipped = (
            rail_trim + gains.pitch_kp_m_per_rad * pitch_error
            - gains.pitch_kd_m_s_per_rad * float(omega_body[1])
            + self._pitch_integral_m
        )
        rail_low = cfg.rail_range[0] + gains.rail_reserve_m
        rail_high = cfg.rail_range[1] - gains.rail_reserve_m
        rail_command = float(np.clip(rail_unclipped, rail_low, rail_high))
        self._pitch_integral_m += self.dt * (
            gains.pitch_ki_m_per_rad_s * pitch_error
            + (rail_command - rail_unclipped) / gains.pitch_tracking_time_s
        )

        forward_acceleration = float(np.dot(target_acceleration[:2], tangent))
        planar_force = self._planar_force(
            forward_speed_ref,
            float(target_velocity[2]),
            np.array([forward_acceleration, float(target_acceleration[2])]),
            pitch_ff,
        )
        # The feedforward force is recomputed at the selected attitude, avoiding
        # retaining the force from a stale or invalid inverse-dynamics root.
        feedforward_surge = float(np.clip(
            planar_force[0], 2 * self.force_limits_n[0], 2 * self.force_limits_n[1]
        ))
        forward_speed_measured = float(body_velocity[0])
        speed_error = forward_speed_command - forward_speed_measured
        surge_unlimited = (
            feedforward_surge + gains.forward_speed_kp_n_per_m_s * speed_error
            + self._surge_integral_n
        )
        yaw_error = self._wrap(yaw_command - float(yaw_rad))
        yaw_unlimited = (
            gains.yaw_kp_nm_per_rad * yaw_error
            + gains.yaw_kd_nm_s_per_rad * (path_yaw_rate - float(omega_body[2]))
            + self._yaw_integral_nm
        )
        motor_commands, motor_forces, achieved = self._allocate(surge_unlimited, yaw_unlimited)
        self._surge_integral_n += self.dt * (
            gains.forward_speed_ki_n_per_m * speed_error
            + (achieved[0] - surge_unlimited) / gains.surge_tracking_time_s
        )
        self._yaw_integral_nm += self.dt * (
            gains.yaw_ki_nm_per_rad_s * yaw_error
            + (achieved[1] - yaw_unlimited) / gains.yaw_tracking_time_s
        )

        self.last_diagnostics = {
            "time_s": time_s,
            "safe_hold": False,
            "forward_speed_command_m_s": forward_speed_command,
            "forward_speed_measured_m_s": forward_speed_measured,
            "vertical_speed_command_m_s": vertical_speed_command,
            "vertical_speed_measured_m_s": float(velocity_world[2]),
            "yaw_command_rad": yaw_command,
            "path_yaw_rate_reference_rad_s": path_yaw_rate,
            "pitch_command_rad": pitch_command,
            "pitch_feedforward_rad": pitch_ff,
            "pitch_root_feasible": pitch_root_feasible,
            "pitch_rad": float(pitch_rad),
            "rail_trim_m": rail_trim,
            "rail_command_m": rail_command,
            "surge_requested_n": float(surge_unlimited),
            "surge_allocated_n": float(achieved[0]),
            "yaw_requested_nm": float(yaw_unlimited),
            "yaw_allocated_nm": float(achieved[1]),
            "left_motor_command": float(motor_commands[0]),
            "right_motor_command": float(motor_commands[1]),
            "left_motor_force_n": float(motor_forces[0]),
            "right_motor_force_n": float(motor_forces[1]),
            "surge_saturated": not np.isclose(achieved[0], surge_unlimited, atol=1e-7),
            "yaw_saturated": not np.isclose(achieved[1], yaw_unlimited, atol=1e-7),
            "rail_saturated": not np.isclose(rail_command, rail_unclipped, atol=1e-9),
            "planar_force_feedforward_vertical_residual_n": float(planar_force_ff[1]),
        }
        return Command(
            left=float(motor_commands[0]),
            right=float(motor_commands[1]),
            rail_position=rail_command,
        )
