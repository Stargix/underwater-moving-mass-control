"""Trajectory tracking through a locally linearized, bounded MPC problem."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from ..scenarios import Command
from .mpc_predictor import ReducedPredictor


@dataclass(frozen=True)
class MPCSettings:
    horizon: int = 10
    prediction_dt: float = 0.20
    max_iterations: int = 24
    max_measurement_age_s: float = 0.16
    solver_budget_s: float | None = None

    def __post_init__(self):
        times = (self.prediction_dt, self.max_measurement_age_s)
        if self.horizon < 2 or self.max_iterations < 1 or any(
            not np.isfinite(t) or t <= 0 for t in times
        ):
            raise ValueError("MPC requires positive timing and at least two horizon steps")
        if self.solver_budget_s is not None and (
            not np.isfinite(self.solver_budget_s) or self.solver_budget_s <= 0
        ):
            raise ValueError("Solver budget must be positive and finite")


@dataclass(frozen=True)
class SolveResult:
    correction: np.ndarray
    status: str
    iterations: int
    initial_cost: float | None = None
    final_cost: float | None = None


class _TimeLimit(Exception):
    pass


class ScipySolver:
    """Minimize a quadratic in actuator corrections with analytic gradients."""

    def solve(self, hessian, gradient, plan, max_iterations, deadline):
        best = np.zeros_like(plan)
        best_cost = 0.0

        def objective(correction):
            nonlocal best, best_cost
            if perf_counter() >= deadline:
                raise _TimeLimit
            product = hessian @ correction
            cost = float(correction @ (0.5 * product + gradient))
            if np.isfinite(cost) and cost < best_cost:
                best, best_cost = correction.copy(), cost
            return cost, product + gradient

        try:
            result = minimize(
                objective,
                best,
                jac=True,
                method="L-BFGS-B",
                bounds=list(zip(-1.0 - plan, 1.0 - plan, strict=True)),
                options={"maxiter": max_iterations, "ftol": 1e-8, "gtol": 1e-5},
            )
        except _TimeLimit:
            return SolveResult(best, "time_limit", 0)
        return SolveResult(best, "converged" if result.success else "solver_limit", result.nit)


class MPCController:
    """Use the same observations and actuator commands as the cascade runner."""

    def __init__(self, vehicle, settings=None, predictor=None, solver=None):
        if len(vehicle.thrusters) != 2 or vehicle.moving_mass <= 0:
            raise ValueError("MPC requires two thrusters and a moving mass")
        self.vehicle = vehicle
        self.settings = settings or MPCSettings()
        self.predictor = predictor if predictor is not None else ReducedPredictor(vehicle)
        self.solver = solver if solver is not None else ScipySolver()
        self.control_dt = 1.0 / vehicle.control_hz
        if self.settings.prediction_dt < self.control_dt:
            raise ValueError("Prediction step cannot be shorter than the control period")
        self.rail_mid = float(np.mean(vehicle.rail_range))
        self.plan = np.zeros((self.settings.horizon, 3))
        self.stage_weights = np.array([60, 60, 250, 6, 6, 25, 0.8, 0.10, 0.2, 0.12])
        weights = np.tile(self.stage_weights, (self.settings.horizon, 1))
        weights[-1] *= 2
        self.sqrt_weights = np.sqrt(weights)
        self.action_weights = np.tile([0.18, 0.18, 0.03], self.settings.horizon)
        self.differences = np.eye(self.predictor.state_size + 3) * 1e-5
        changes = np.eye(self.plan.size) - np.eye(self.plan.size, k=-3)
        self.action_cost = np.diag(self.action_weights) + 0.5 * changes.T @ changes
        self.reset()

    @property
    def parameters(self):
        return {
            **asdict(self.settings),
            "predictor": type(self.predictor).__name__,
            "rail_lag_s": getattr(self.predictor, "rail_lag_s", None),
            "solver": type(self.solver).__name__,
            "stage_weights": self.stage_weights.tolist(),
            "action_weights": self.action_weights[:3].tolist(),
        }

    def reset(self):
        self.plan.fill(0)
        self.previous_time = None
        self.previous_action = np.zeros(3)
        self.rail_reference = self.rail_mid
        self.reference = None
        self.reference_sample = None
        self.last_diagnostics = {}

    def _initial_state(self, observation):
        fields = (
            ("position_world_m", (3,)),
            ("linear_velocity_world_m_s", (3,)),
            ("quaternion_wxyz", (4,)),
            ("angular_velocity_body_rad_s", (3,)),
            ("rail_position_m", ()),
        )
        values = []
        for key, shape in fields:
            value = np.asarray(observation.get(key), dtype=float)
            if value.shape != shape or not np.isfinite(value).all():
                return None
            values.append(value)
        ages = np.array(
            [observation.get(f"{key}_age_s") for key in ("position", "attitude", "encoder")],
            dtype=float,
        )
        max_age = self.settings.max_measurement_age_s
        if not np.isfinite(ages).all() or np.any((ages < -1e-8) | (ages > max_age)):
            return None
        position, velocity, quaternion, rates, rail = values
        if np.linalg.norm(quaternion) < 1e-8:
            return None
        yaw, pitch, _ = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_euler("ZYX")
        estimated_reference = self.rail_reference if self.previous_time is not None else rail
        return np.r_[
            position + ages[0] * velocity, velocity, yaw, pitch, rates[1:], rail,
            np.clip(estimated_reference, *self.vehicle.rail_range),
        ]

    def _quadratic(self, initial, targets):
        state = initial
        horizon = self.settings.horizon
        n = self.predictor.state_size
        sensitivity = np.zeros((n, horizon * 3))
        residual = np.empty((horizon, 10))
        jacobian = np.empty((horizon, 10, horizon * 3))
        for i, action in enumerate(self.plan):
            # A nominal plan pushing past a stop has zero local rail authority.
            # Linearize at the feasible rate so an inward correction stays visible.
            travel = self.settings.prediction_dt * self.vehicle.rail_reference_slew_rate
            low, high = self.vehicle.rail_range
            action[2] = np.clip(action[2], (low - state[11]) / travel, (high - state[11]) / travel)
            point = np.r_[state, action]
            perturbations = np.vstack((point, point + self.differences, point - self.differences))
            predictions = self.predictor.step(
                perturbations[:, :n], perturbations[:, n:], self.settings.prediction_dt
            )
            state = predictions[0]
            derivative = ((predictions[1 : n + 4] - predictions[n + 4 :]) / 2e-5).T
            sensitivity = derivative[:, :n] @ sensitivity
            sensitivity[:, 3 * i : 3 * (i + 1)] += derivative[:, n:]
            residual[i] = state[:10] - targets[i]
            residual[i, 6] = (residual[i, 6] + np.pi) % (2 * np.pi) - np.pi
            jacobian[i] = sensitivity[:10]
        weighted_jacobian = jacobian * self.sqrt_weights[..., None]
        matrix = weighted_jacobian.reshape(horizon * 10, horizon * 3)
        hessian = matrix.T @ matrix + self.action_cost
        gradient = matrix.T @ (self.sqrt_weights * residual).ravel()
        gradient += self.action_cost @ self.plan.ravel()
        gradient[:3] -= 0.5 * self.previous_action
        return hessian, gradient

    def _preview(self, reference, times):
        if reference is not self.reference:
            self.reference = reference
            self.reference_sample = lru_cache(maxsize=512)(reference.sample)
        samples = [self.reference_sample(round(float(t), 9)) for t in times]
        positions, velocities = zip(*samples, strict=True)
        return np.asarray(positions), np.asarray(velocities)

    def _solve_plan(self, initial, targets, deadline):
        started = perf_counter()
        hessian, gradient = self._quadratic(initial, targets)
        quadratic_s = perf_counter() - started
        if np.isfinite(hessian).all() and np.isfinite(gradient).all():
            started = perf_counter()
            result = self.solver.solve(
                hessian, gradient, self.plan.ravel(), self.settings.max_iterations, deadline
            )
            solver_s = perf_counter() - started
        else:
            result = SolveResult(np.zeros(self.plan.size), "invalid_prediction", 0)
            solver_s = 0.0
        self._solve_timing = {"quadratic_s": quadratic_s, "solver_s": solver_s}
        return result

    def __call__(self, observation, reference):
        deadline = perf_counter() + (self.settings.solver_budget_s or self.control_dt)
        initial = self._initial_state(observation)
        time_s = observation.get("time_s")
        if initial is None or time_s is None or not np.isfinite(time_s) or time_s < 0:
            self.reset()
            self.last_diagnostics = {"safe_hold": True, "solver_status": "invalid_measurement"}
            return Command(rail_position=self.rail_mid)
        dt = self.settings.prediction_dt
        grid = np.arange(self.settings.horizon) * dt
        if self.previous_time is not None:
            shift = time_s - self.previous_time
            if shift < 0:
                self.reset()
                initial[11] = np.clip(initial[10], *self.vehicle.rail_range)
            else:
                self.plan = np.column_stack(
                    [np.interp(grid + shift, grid, column) for column in self.plan.T]
                )
        self.previous_time = time_s
        positions, velocities = self._preview(reference, time_s + dt + grid)
        targets = np.zeros((self.settings.horizon, 10))
        targets[:, :3] = positions
        targets[:, 3:6] = velocities
        moving = np.linalg.norm(velocities[:, :2], axis=1) > 0.005
        heading = initial[6]
        for i, velocity in enumerate(velocities):
            if moving[i]:
                heading = np.arctan2(velocity[1], velocity[0])
            targets[i, 6] = heading
        result = self._solve_plan(initial, targets, deadline)
        correction = np.asarray(result.correction)
        status = result.status
        if correction.shape == (self.plan.size,) and np.isfinite(correction).all():
            self.plan = np.clip(self.plan.ravel() + correction, -1, 1).reshape(self.plan.shape)
        else:
            status = "invalid_solution"
        left, right, rail = self.plan[0]
        self.previous_action[:] = self.plan[0]
        self.rail_reference = float(np.clip(
            initial[11] + rail * self.vehicle.rail_reference_slew_rate * self.control_dt,
            *self.vehicle.rail_range,
        ))
        self.last_diagnostics = {
            "safe_hold": False,
            **self._solve_timing,
            "solver_status": status,
            "solver_iterations": int(result.iterations),
            "solver_initial_cost": result.initial_cost,
            "solver_final_cost": result.final_cost,
            "left_motor_command": float(left),
            "right_motor_command": float(right),
        }
        return Command(float(left), float(right), self.rail_reference)


def slew_only_mpc(vehicle):
    """Same optimizer and costs with a slew-only carriage predictor."""
    return MPCController(vehicle, predictor=ReducedPredictor(vehicle, rail_lag_s=0.0))


def calibrated_rail_mpc(vehicle):
    """Nominal simulated rail fit from the independent calibration sequences."""
    return MPCController(vehicle, predictor=ReducedPredictor(vehicle, rail_lag_s=0.1751145493))


def offline_slew_mpc(vehicle):
    return MPCController(
        vehicle, settings=MPCSettings(solver_budget_s=0.5, max_iterations=60),
        predictor=ReducedPredictor(vehicle, rail_lag_s=0.0),
    )


def offline_calibrated_mpc(vehicle):
    return MPCController(
        vehicle, settings=MPCSettings(solver_budget_s=0.5, max_iterations=60),
        predictor=ReducedPredictor(vehicle, rail_lag_s=0.1751145493),
    )


def offline_generic_rail_mpc(vehicle):
    """Use the same offline MPC settings with a generic first-order rail model."""
    return MPCController(
        vehicle,
        settings=MPCSettings(solver_budget_s=0.5, max_iterations=60),
        predictor=ReducedPredictor(vehicle, rail_lag_s=0.25),
    )
