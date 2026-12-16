from time import perf_counter

import numpy as np

from rov_mjlab.controllers.mpc import MPCController
from rov_mjlab.controllers.nmpc import NonlinearMPCController
from rov_mjlab.params import load_config
from rov_mjlab.references import make_maneuver_benchmark


def test_nonlinear_cost_matches_linearized_gradient():
    cfg = load_config("configs/thibault_rov_provisional.yaml")
    local = MPCController(cfg)
    nonlinear = NonlinearMPCController(cfg)
    local.plan[:] = 0.1
    nonlinear.plan[:] = local.plan
    initial = np.r_[cfg.initial_position, np.zeros(9)]
    targets = np.zeros((local.settings.horizon, 10))
    targets[:, 2] = -3.0
    _, gradient = local._quadratic(initial, targets)
    flat = nonlinear.plan.ravel().copy()
    numerical = np.empty_like(flat)
    for index in range(flat.size):
        step = np.zeros_like(flat)
        step[index] = 1e-5
        numerical[index] = (
            nonlinear.rollout_cost(initial, targets, flat + step)
            - nonlinear.rollout_cost(initial, targets, flat - step)
        ) / 2e-5
    np.testing.assert_allclose(gradient, numerical, rtol=3e-3, atol=2e-4)
    cost, nonlinear_gradient = nonlinear.rollout_cost_gradient(initial, targets, flat)
    np.testing.assert_allclose(cost, nonlinear.rollout_cost(initial, targets, flat))
    np.testing.assert_allclose(nonlinear_gradient, numerical, rtol=3e-3, atol=2e-4)


def test_nonlinear_timeout_retains_feasible_previous_plan():
    cfg = load_config("configs/thibault_rov_provisional.yaml")
    controller = NonlinearMPCController(cfg)
    controller.plan[:] = 0.1
    initial = np.r_[cfg.initial_position, np.zeros(9)]
    targets = np.zeros((controller.settings.horizon, 10))
    result = controller._solve_plan(initial, targets, perf_counter() - 1)
    assert result.status == "time_limit"
    np.testing.assert_array_equal(result.correction, np.zeros(controller.plan.size))


def test_nonlinear_solver_reduces_actual_rollout_cost():
    cfg = load_config("configs/thibault_rov_provisional.yaml")
    controller = NonlinearMPCController(cfg)
    initial = np.r_[cfg.initial_position, np.zeros(9)]
    targets = np.zeros((controller.settings.horizon, 10))
    targets[:, 0] = np.linspace(0.01, 0.2, controller.settings.horizon)
    targets[:, 2] = -3.0
    before = controller.rollout_cost(initial, targets, controller.plan)
    result = controller._solve_plan(initial, targets, perf_counter() + 3.0)
    after = controller.rollout_cost(initial, targets, controller.plan.ravel() + result.correction)
    assert after < before
    assert np.all(np.abs(controller.plan.ravel() + result.correction) <= 1)


def test_nonlinear_controller_call_records_solver_timing():
    cfg = load_config("configs/thibault_rov_provisional.yaml")
    controller = NonlinearMPCController(cfg)
    observation = {
        "time_s": 0.0,
        "position_world_m": np.asarray(cfg.initial_position),
        "linear_velocity_world_m_s": np.zeros(3),
        "quaternion_wxyz": np.array([1.0, 0.0, 0.0, 0.0]),
        "angular_velocity_body_rad_s": np.zeros(3),
        "rail_position_m": 0.0,
        "position_age_s": 0.0,
        "attitude_age_s": 0.0,
        "encoder_age_s": 0.0,
    }
    controller(observation, make_maneuver_benchmark("helix", cfg.initial_position))
    assert controller.last_diagnostics["safe_hold"] is False
    assert controller.last_diagnostics["solver_s"] >= 0.0
    assert controller.last_diagnostics["rollout_setup_s"] >= 0.0
