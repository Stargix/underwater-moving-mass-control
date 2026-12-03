"""Experimental predictive controller for the underactuated Charlie profile."""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from ..marine.thrusters import allocation_matrix, target_force
from ..scenarios import Command


@dataclass(frozen=True)
class MPCSettings:
    horizon: int = 10
    prediction_dt: float = 0.3
    max_iterations: int = 25
    max_measurement_age_s: float = 0.16


class ReducedPredictor:
    """Approximate 3D surge, yaw and pitch dynamics with a moving carriage."""

    def __init__(self, vehicle):
        self.vehicle = vehicle
        self.allocation = allocation_matrix(vehicle)

    def step(self, state, action, dt):
        cfg = self.vehicle
        x = state.copy()
        position, speed, yaw, yaw_rate, pitch, pitch_rate, rail = (
            x[:3],
            x[3],
            x[4],
            x[5],
            x[6],
            x[7],
            x[8],
        )
        forces = target_force(action[:2], cfg)
        wrench = self.allocation @ forces
        mass = cfg.mass + cfg.added_mass[0]
        yaw_inertia = cfg.total_inertia[2] + cfg.added_mass[5]
        pitch_inertia = cfg.total_inertia[1] + cfg.added_mass[4]
        drag = cfg.drag_linear_v[0] * speed + cfg.drag_quadratic_v[0] * abs(speed) * speed
        yaw_drag = (
            cfg.drag_linear_w[2] * yaw_rate + cfg.drag_quadratic_w[2] * abs(yaw_rate) * yaw_rate
        )
        pitch_drag = (
            cfg.drag_linear_w[1] * pitch_rate
            + cfg.drag_quadratic_w[1] * abs(pitch_rate) * pitch_rate
        )
        buoyancy = cfg.water_density * cfg.volume * cfg.gravity
        pitch_torque = cfg.moving_mass * cfg.gravity * rail * np.cos(pitch)
        pitch_torque -= buoyancy * cfg.buoyancy_center[2] * np.sin(pitch)
        position += dt * np.array(
            [
                speed * np.cos(pitch) * np.cos(yaw),
                speed * np.cos(pitch) * np.sin(yaw),
                -speed * np.sin(pitch),
            ]
        )
        x[3] += dt * (wrench[0] - drag) / mass
        x[4] += dt * yaw_rate
        x[5] += dt * (wrench[5] - yaw_drag) / yaw_inertia
        x[6] += dt * pitch_rate
        x[7] += dt * (pitch_torque - pitch_drag) / pitch_inertia
        x[8] += np.clip(
            action[2] - rail, -cfg.rail_reference_slew_rate * dt, cfg.rail_reference_slew_rate * dt
        )
        return x


class ScipySolver:
    """Bounded shooting optimizer with a warm start."""

    def solve(self, objective, initial, bounds, max_iterations):
        return minimize(
            objective,
            initial,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": max_iterations},
        )


class MPCController:
    """Time-indexed position tracking through bounded actuator commands."""

    def __init__(self, vehicle, settings=None, predictor=None, solver=None):
        if len(vehicle.thrusters) != 2 or vehicle.moving_mass <= 0:
            raise ValueError("MPC requires two thrusters and a moving mass")
        self.vehicle = vehicle
        self.settings = settings or MPCSettings()
        self.predictor = predictor or ReducedPredictor(vehicle)
        self.solver = solver or ScipySolver()
        self.plan = np.zeros((self.settings.horizon, 3))
        self.last_diagnostics = {}

    @property
    def parameters(self):
        return asdict(self.settings)

    def reset(self):
        self.plan.fill(0)
        self.last_diagnostics = {}

    def __call__(self, observation, reference):
        required = (
            "position_world_m",
            "linear_velocity_world_m_s",
            "quaternion_wxyz",
            "angular_velocity_body_rad_s",
            "rail_position_m",
            "position_age_s",
            "attitude_age_s",
            "encoder_age_s",
        )
        if any(observation.get(key) is None for key in required):
            self.last_diagnostics = {"safe_hold": True, "reason": "missing observation"}
            return Command()
        ages = [observation[key] for key in required[-3:]]
        values = [np.asarray(observation[key]) for key in required[:-3]]
        if (
            any(not np.isfinite(value).all() for value in values)
            or max(ages) > self.settings.max_measurement_age_s
        ):
            self.reset()
            self.last_diagnostics = {"safe_hold": True, "reason": "invalid observation"}
            return Command()
        q = values[2]
        rotation = Rotation.from_quat(q[[1, 2, 3, 0]])
        yaw, pitch, _ = rotation.as_euler("ZYX")
        speed = rotation.inv().apply(values[1])[0]
        omega = values[3]
        initial = np.array([*values[0], speed, yaw, omega[2], pitch, omega[1], values[4]])
        settings = self.settings
        times = observation["time_s"] + settings.prediction_dt * np.arange(1, settings.horizon + 1)
        targets, _ = reference.preview(times)

        def objective(flat):
            actions = flat.reshape(settings.horizon, 3)
            state = initial.copy()
            cost = 0.0
            for action, target in zip(actions, targets, strict=True):
                state = self.predictor.step(state, action, settings.prediction_dt)
                error = state[:3] - target
                cost += 30 * np.dot(error, error) + 0.08 * np.dot(action[:2], action[:2])
                cost += 2 * state[6] ** 2 + 0.02 * (action[2] / 0.07) ** 2
            return cost

        bounds = [(-1.0, 1.0), (-1.0, 1.0), self.vehicle.rail_range] * settings.horizon
        result = self.solver.solve(objective, self.plan.ravel(), bounds, settings.max_iterations)
        if not np.isfinite(result.x).all():
            self.reset()
            self.last_diagnostics = {"safe_hold": True, "reason": "solver nonfinite"}
            return Command()
        actions = result.x.reshape(settings.horizon, 3)
        command = actions[0].copy()
        self.plan[:-1] = actions[1:]
        self.plan[-1] = actions[-1]
        self.last_diagnostics = {
            "safe_hold": False,
            "solver_success": bool(result.success),
            "solver_iterations": int(result.nit),
        }
        return Command(*command)
