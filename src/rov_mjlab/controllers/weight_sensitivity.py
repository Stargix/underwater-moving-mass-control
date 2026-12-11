"""Small development-only weight perturbations for the calibrated MPC."""

import numpy as np

from rov_mjlab.controllers.mpc import MPCController, MPCSettings
from rov_mjlab.controllers.mpc_predictor import ReducedPredictor

WEIGHT_CASES = {
    "shared": (1.0, 1.0),
    "vertical_x2": (2.0, 1.0),
    "rail_effort_half": (1.0, 0.5),
    "vertical_x2_rail_effort_half": (2.0, 0.5),
}


def calibrated_weight_case(vehicle, case="shared"):
    if case not in WEIGHT_CASES:
        raise ValueError(f"Unknown weight case: {case}")
    vertical_scale, rail_scale = WEIGHT_CASES[case]
    controller = MPCController(
        vehicle,
        settings=MPCSettings(horizon=10, prediction_dt=0.2, solver_budget_s=0.5, max_iterations=60),
        predictor=ReducedPredictor(vehicle, rail_lag_s=0.1751145493),
    )
    controller.stage_weights[2] *= vertical_scale
    weights = np.tile(controller.stage_weights, (controller.settings.horizon, 1))
    weights[-1] *= 2
    controller.sqrt_weights = np.sqrt(weights)
    controller.action_weights[2::3] *= rail_scale
    changes = np.eye(controller.plan.size) - np.eye(controller.plan.size, k=-3)
    controller.action_cost = np.diag(controller.action_weights) + 0.5 * changes.T @ changes
    controller.weight_case = case
    return controller


def calibrated_shared_weights(vehicle):
    return calibrated_weight_case(vehicle, "shared")


def calibrated_vertical_x2(vehicle):
    return calibrated_weight_case(vehicle, "vertical_x2")


def calibrated_rail_effort_half(vehicle):
    return calibrated_weight_case(vehicle, "rail_effort_half")


def calibrated_vertical_x2_rail_effort_half(vehicle):
    return calibrated_weight_case(vehicle, "vertical_x2_rail_effort_half")
