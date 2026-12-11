"""Offline MPC factories for a small, shared horizon sensitivity study."""

from rov_mjlab.controllers.mpc import MPCController, MPCSettings
from rov_mjlab.controllers.mpc_predictor import ReducedPredictor


def _controller(vehicle, lag, horizon):
    return MPCController(
        vehicle,
        settings=MPCSettings(horizon=horizon, solver_budget_s=0.5, max_iterations=60),
        predictor=ReducedPredictor(vehicle, rail_lag_s=lag),
    )


def zero_h8(vehicle):
    return _controller(vehicle, 0.0, 8)


def generic_h8(vehicle):
    return _controller(vehicle, 0.25, 8)


def calibrated_h8(vehicle):
    return _controller(vehicle, 0.1751145493, 8)


def zero_h12(vehicle):
    return _controller(vehicle, 0.0, 12)


def generic_h12(vehicle):
    return _controller(vehicle, 0.25, 12)


def calibrated_h12(vehicle):
    return _controller(vehicle, 0.1751145493, 12)
