from time import perf_counter

import numpy as np
import pytest

from rov_mjlab.controllers.mpc import MPCController, ScipySolver
from rov_mjlab.controllers.mpc_predictor import ReducedPredictor
from rov_mjlab.params import load_config
from rov_mjlab.references import make_maneuver_benchmark
from rov_mjlab.scenarios import Command
from rov_mjlab.sim.cpu_backend import CpuROV


@pytest.mark.parametrize("action", [(0.18, 0.18, 0), (0.12, 0.25, 0.9), (-0.08, 0.10, -0.9)])
def test_reduced_predictor_agrees_with_short_open_loop_plant_rollout(action):
    cfg = load_config("configs/thibault_rov_provisional.yaml")
    model = ReducedPredictor(cfg)
    plant = CpuROV(cfg)
    state = np.r_[cfg.initial_position, np.zeros(9)]
    for k in range(10):
        state = model.step(state, action, 0.2)
        for j in range(10):
            t = (k * 10 + j + 1) / cfg.control_hz
            target = t * cfg.rail_reference_slew_rate * action[2]
            plant.step(Command(action[0], action[1], target))
    actual = plant.state()
    assert np.linalg.norm(state[:3] - actual["position_world_m"]) < 0.05
    assert np.linalg.norm(state[6:8] - actual["roll_pitch_yaw_rad"][[2, 1]]) < 0.12
    assert abs(state[10] - actual["rail_position_m"]) < 0.01


def test_solver_keeps_feasible_command_at_bound_and_on_timeout():
    solver = ScipySolver()
    plan = np.array([0.9, -0.8, 0.0])
    result = solver.solve(np.eye(3), np.array([-3.0, 3.0, 0.0]), plan, 20, perf_counter() + 1)
    np.testing.assert_allclose(plan + result.correction, [1.0, -1.0, 0.0])
    assert result.status == "converged"
    result = solver.solve(np.eye(3), np.ones(3), plan, 20, perf_counter() - 1)
    np.testing.assert_array_equal(result.correction, 0)
    assert result.status == "time_limit"


def test_mpc_safe_hold_when_measurements_missing():
    controller = MPCController(load_config("configs/thibault_rov_provisional.yaml"))
    action = controller({}, make_maneuver_benchmark("depth-only"))
    assert (action.left, action.right, action.rail_position) == (0, 0, 0)
    assert controller.last_diagnostics["safe_hold"]


def test_mpc_recovers_inward_rail_authority_at_upper_stop():
    cfg = load_config("configs/thibault_rov_provisional.yaml")
    controller = MPCController(cfg)
    controller.plan[:, 2] = 1.0
    high = cfg.rail_range[1]
    state = np.array([0.0, 0.0, -3.15, 0.18, 0.0, -0.02, 0.0, 0.2, 0.0, 0.0, high, high])
    targets = np.zeros((controller.settings.horizon, 10))
    targets[:, 2] = -3.0
    targets[:, 0] = 0.18 * controller.settings.prediction_dt * np.arange(1, len(targets) + 1)
    targets[:, 3] = 0.18
    hessian, gradient = controller._quadratic(state, targets)
    result = controller.solver.solve(
        hessian, gradient, controller.plan.ravel(), 45, perf_counter() + 1
    )
    assert controller.plan[0, 2] == 0
    assert result.correction[2] < 0
