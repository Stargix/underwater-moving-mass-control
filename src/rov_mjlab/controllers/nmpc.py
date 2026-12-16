"""Direct nonlinear rollout comparison using the reduced MPC predictor."""

from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from .mpc import MPCController, MPCSettings, SolveResult, _TimeLimit
from .mpc_predictor import ReducedPredictor


class NonlinearMPCController(MPCController):
    """Optimize bounded action sequences against nonlinear predicted dynamics."""

    def rollout_cost(self, initial, targets, plan):
        actions = np.asarray(plan).reshape(self.settings.horizon, 3)
        state = initial.copy()
        error_cost = 0.0
        for index, action in enumerate(actions):
            state = self.predictor.step(state, action, self.settings.prediction_dt)
            error = state[:10] - targets[index]
            error[6] = (error[6] + np.pi) % (2 * np.pi) - np.pi
            error_cost += float(np.sum((self.sqrt_weights[index] * error) ** 2))
        flat = actions.ravel()
        return 0.5 * (error_cost + flat @ self.action_cost @ flat) - 0.5 * float(
            self.previous_action @ flat[:3]
        )

    def rollout_cost_gradient(self, initial, targets, plan):
        actions = np.asarray(plan).reshape(self.settings.horizon, 3)
        state = initial.copy()
        sensitivity = np.zeros((self.predictor.state_size, actions.size))
        cost = 0.0
        gradient = np.zeros(actions.size)
        for index, action in enumerate(actions):
            point = np.r_[state, action]
            samples = np.vstack((point, point + self.differences, point - self.differences))
            count = self.predictor.state_size
            predictions = self.predictor.step(
                samples[:, :count], samples[:, count:], self.settings.prediction_dt
            )
            state = predictions[0]
            derivative = ((predictions[1:count + 4] - predictions[count + 4:]) / 2e-5).T
            sensitivity = derivative[:, :count] @ sensitivity
            sensitivity[:, 3 * index:3 * (index + 1)] += derivative[:, count:]
            error = state[:10] - targets[index]
            error[6] = (error[6] + np.pi) % (2 * np.pi) - np.pi
            weighted = self.sqrt_weights[index] ** 2 * error
            cost += 0.5 * float(error @ weighted)
            gradient += sensitivity[:10].T @ weighted
        flat = actions.ravel()
        cost += 0.5 * float(flat @ self.action_cost @ flat)
        cost -= 0.5 * float(self.previous_action @ flat[:3])
        gradient += self.action_cost @ flat
        gradient[:3] -= 0.5 * self.previous_action
        return cost, gradient

    def _solve_plan(self, initial, targets, deadline):
        setup_started = perf_counter()
        initial_plan = self.plan.ravel().copy()
        best = initial_plan.copy()
        best_cost = self.rollout_cost(initial, targets, best)
        initial_cost = best_cost
        setup_s = perf_counter() - setup_started
        solver_started = perf_counter()

        def objective(plan):
            nonlocal best, best_cost
            if perf_counter() >= deadline:
                raise _TimeLimit
            cost, gradient = self.rollout_cost_gradient(initial, targets, plan)
            if np.isfinite(cost) and cost < best_cost:
                best, best_cost = plan.copy(), cost
            return cost, gradient

        try:
            result = minimize(
                objective, initial_plan, method="L-BFGS-B", jac=True,
                bounds=[(-1.0, 1.0)] * initial_plan.size,
                options={"maxiter": self.settings.max_iterations, "ftol": 1e-8},
            )
            status = "converged" if result.success else "solver_limit"
            iterations = result.nit
        except _TimeLimit:
            status, iterations = "time_limit", 0
        self._solve_timing = {
            "rollout_setup_s": setup_s,
            "solver_s": perf_counter() - solver_started,
        }
        return SolveResult(best - initial_plan, status, iterations, initial_cost, best_cost)


def slew_only_nmpc(vehicle):
    return NonlinearMPCController(vehicle, predictor=ReducedPredictor(vehicle, rail_lag_s=0.0))


def calibrated_rail_nmpc(vehicle):
    return NonlinearMPCController(
        vehicle, predictor=ReducedPredictor(vehicle, rail_lag_s=0.1751145493)
    )


def offline_slew_nmpc(vehicle):
    return NonlinearMPCController(
        vehicle, settings=MPCSettings(solver_budget_s=0.5, max_iterations=60),
        predictor=ReducedPredictor(vehicle, rail_lag_s=0.0),
    )


def offline_calibrated_nmpc(vehicle):
    return NonlinearMPCController(
        vehicle, settings=MPCSettings(solver_budget_s=0.5, max_iterations=60),
        predictor=ReducedPredictor(vehicle, rail_lag_s=0.1751145493),
    )
