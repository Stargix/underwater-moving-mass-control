from types import SimpleNamespace

import numpy as np

from rov_mjlab.params import load_config
from rov_mjlab.spatial_benchmark import suite
from rov_mjlab.spatial_metrics import evaluate


def make_trial(error_at=None):
    reference = suite()["spatial_s"]
    times = np.arange(0, reference.duration_s + 1, 1.0)
    states = []
    for time in times:
        position, _ = reference.sample(time)
        position = position.copy()
        if error_at is not None and time == error_at:
            position[2] += 0.2
        states.append({"time_s": time, "position_world_m": position, "rail_position_m": 0.0})
    return SimpleNamespace(
        states=states,
        reference=reference,
        status="completed",
        computation_s=[],
        actions=[],
        controller_log=[],
        settings=SimpleNamespace(pulses=()),
        vehicle=SimpleNamespace(control_hz=50, rail_range=(-0.07, 0.07)),
    )


def test_success_checks_the_gap_between_maneuvers():
    assert evaluate(make_trial())["tracking_success"]
    assert not evaluate(make_trial(error_at=42))["tracking_success"]


def test_incomplete_trial_cannot_succeed():
    trial = make_trial()
    trial.status = "domain_exit"
    assert not evaluate(trial)["tracking_success"]


def test_temporal_gates_record_crossings_and_reject_missed_route():
    trial = make_trial()
    result = evaluate(trial)
    assert result["gates"]
    assert all(gate["within_tolerance"] for gate in result["gates"])
    for state in trial.states:
        state["position_world_m"] = state["position_world_m"] + [0, 1, 0]
    result = evaluate(trial)
    assert not result["tracking_success"]
    assert any(not gate["within_tolerance"] for gate in result["gates"])


def test_yaw_margin_uses_the_same_total_thrust():
    trial = make_trial()
    trial.vehicle = load_config("configs/thibault_rov_provisional.yaml")
    for state in trial.states:
        state["thrust_n"] = [5.0, 5.0]
    result = evaluate(trial)
    assert np.isclose(result["minimum_yaw_margin_nm"], 1.5054)
