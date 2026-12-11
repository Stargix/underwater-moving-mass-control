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


def test_phase_metrics_capture_error_and_actuator_limits():
    trial = make_trial(error_at=30)
    for state in trial.states:
        if state["time_s"] == 30:
            state["rail_position_m"] = 0.07
            state["rail_velocity_m_s"] = 0.03
    trial.actions = [{"time_s": 30.0, "applied_motors": [1.0, 0.0]}]
    phase = evaluate(trial)["phases"]["depth_1"]
    assert np.isclose(phase["vertical_peak_m"], 0.2)
    assert phase["rail_limit_fraction"] > 0
    assert np.isclose(phase["rail_peak_speed_m_s"], 0.03)
    assert np.isclose(phase["motor_saturation_fraction"], 0.5)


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


def test_confirmation_corridor_checks_start_and_requires_completion():
    nominal = evaluate(make_trial(), horizontal_tolerance_m=0.05, vertical_tolerance_m=0.04)
    assert nominal["corridor_all_time"]
    assert nominal["confirmation_success"]
    initial_error = evaluate(
        make_trial(error_at=0), horizontal_tolerance_m=0.05, vertical_tolerance_m=0.04
    )
    assert not initial_error["corridor_all_time"]
    assert not initial_error["confirmation_success"]
    assert initial_error["tracking_success"]  # Original maneuver-only result remains available.
    incomplete = make_trial()
    incomplete.status = "domain_exit"
    assert not evaluate(incomplete)["confirmation_success"]


def test_solver_time_summary_handles_safe_hold_and_unavailable_values():
    trial = make_trial()
    trial.controller_log = [
        {"safe_hold": True},
        {"solver_s": 0.002, "quadratic_s": 0.004},
        {"solver_s": 0.004, "quadratic_s": 0.006},
    ]
    timing = evaluate(trial)["solver_timing_s"]
    assert timing["solver_s"]["count"] == 2
    assert timing["solver_s"]["max"] == 0.004
