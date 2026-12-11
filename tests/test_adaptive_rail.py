"""Focused checks for causal rail estimator boundaries."""
import numpy as np
from rov_mjlab.controllers.adaptive_rail import AdaptiveRailMPC
from rov_mjlab.controllers.mpc import MPCController
from rov_mjlab.params import load_config
from rov_mjlab.scenarios import Command


def test_estimator_pauses_at_stops_and_bad_timestamps(monkeypatch):
    monkeypatch.setattr(MPCController, "__call__", lambda self, obs, ref: Command())
    controller = AdaptiveRailMPC(load_config("configs/thibault_rov_provisional.yaml"))
    controller.samples.extend([(0.003,0.001)]*30)
    controller.previous_stamp=0.
    controller.previous_encoder=.069
    controller.reference_for_interval=.07
    controller({"encoder_sample_time_s":.02,"rail_position_m":.069},None)
    assert controller.last_diagnostics["rail_adaptation_status"]=="near_stop"
    assert len(controller.samples)==0
    assert controller.predictor.rail_lag_s==controller.initial_tau
    controller.samples.extend([(0.003,0.001)]*30)
    controller({"encoder_sample_time_s":.08,"rail_position_m":.05},None)
    assert controller.last_diagnostics["rail_adaptation_status"]=="invalid_timestamp"
    assert len(controller.samples)==0
    controller({"encoder_sample_time_s":None,"rail_position_m":None},None)
    assert controller.last_diagnostics["rail_adaptation_status"]=="invalid_encoder"


def test_frozen_predictor_matches_calibrated_quadratic():
    from rov_mjlab.controllers.mpc import offline_calibrated_mpc
    vehicle=load_config("configs/thibault_rov_provisional.yaml")
    fixed=offline_calibrated_mpc(vehicle)
    frozen=AdaptiveRailMPC(vehicle,adapt=False)
    initial=np.array([0,0,-3,.1,0,0,0,.05,0,0,.02,.025])
    targets=np.tile(initial[:10],(10,1))
    fixed.plan[:]=.01
    frozen.plan[:]=.01
    h,g=fixed._quadratic(initial.copy(),targets)
    other_h,other_g=frozen._quadratic(initial.copy(),targets)
    np.testing.assert_allclose(h,other_h,atol=1e-12)
    np.testing.assert_allclose(g,other_g,atol=1e-12)
