"""Symmetric finite weight grid for both rail predictors."""

import numpy as np

from rov_mjlab.controllers.mpc import MPCController, MPCSettings
from rov_mjlab.controllers.mpc_predictor import ReducedPredictor

GRID = {
    "shared": (1.0, 1.0),
    "vertical_x2": (2.0, 1.0),
    "rail_half": (1.0, 0.5),
    "both": (2.0, 0.5),
}


def make(vehicle, predictor, case, horizon):
    z, rail = GRID[case]
    lag = {"zero": 0.0, "calibrated": 0.1751145493}[predictor]
    c = MPCController(
        vehicle,
        settings=MPCSettings(
            horizon=horizon, prediction_dt=0.2, solver_budget_s=0.5, max_iterations=60
        ),
        predictor=ReducedPredictor(vehicle, rail_lag_s=lag),
    )
    c.stage_weights[2] *= z
    weights = np.tile(c.stage_weights, (horizon, 1))
    weights[-1] *= 2
    c.sqrt_weights = np.sqrt(weights)
    c.action_weights[2::3] *= rail
    changes = np.eye(c.plan.size) - np.eye(c.plan.size, k=-3)
    c.action_cost = np.diag(c.action_weights) + 0.5 * changes.T @ changes
    return c


def __getattr__(name):
    # Names are static and validated; no user-provided code is evaluated.
    for predictor in ("zero", "calibrated"):
        for case in GRID:
            for horizon in (10, 12):
                if name == f"{predictor}__{case}__h{horizon}":
                    return lambda vehicle: make(vehicle, predictor, case, horizon)
    raise AttributeError(name)
