import numpy as np

from rov_mjlab.controllers.mpc import MPCController, ReducedPredictor
from rov_mjlab.params import load_config
from rov_mjlab.references import make_maneuver_benchmark


def test_reduced_predictor_preserves_equilibrium_and_limits_rail_rate():
    cfg = load_config("configs/thibault_rov_provisional.yaml")
    model = ReducedPredictor(cfg)
    state = np.zeros(9)
    result = model.step(state, np.array([0.0, 0.0, 0.07]), 0.1)
    assert result[8] == cfg.rail_reference_slew_rate * 0.1
    np.testing.assert_allclose(result[:8], 0, atol=1e-12)
    np.testing.assert_allclose(state, 0, atol=1e-12)


def test_mpc_safe_hold_when_measurements_missing():
    controller = MPCController(load_config("configs/thibault_rov_provisional.yaml"))
    action = controller({}, make_maneuver_benchmark("depth-only"))
    assert (action.left, action.right, action.rail_position) == (0, 0, 0)
    assert controller.last_diagnostics["safe_hold"]
