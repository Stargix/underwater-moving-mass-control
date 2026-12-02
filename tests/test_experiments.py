from dataclasses import replace

import numpy as np
import pytest

from rov_mjlab.experiments import Pulse, TrialCfg, run_trial, save_trial
from rov_mjlab.params import load_config
from rov_mjlab.references import Maneuver
from rov_mjlab.scenarios import Command
from rov_mjlab.sensors import Measurements, SensorCfg
from rov_mjlab.sim.cpu_backend import CpuROV

CFG = load_config("configs/generic_rov.yaml")


def test_sensor_latency_and_velocity_are_causal():
    sim = CpuROV(CFG)
    sensor = Measurements(SensorCfg(position_delay_s=0.06, velocity_filter_s=0.0), 50, 7)
    states, observed = [], []
    for i in range(12):
        state = sim.state()
        state["position_world_m"] = np.array([2 * state["time_s"], 0, -3])
        state["linear_velocity_world_m_s"] = np.ones(3) * 1000  # must never leak
        states.append(state)
        observed.append(sensor.update(state))
        sim.step(Command())
    assert "position_world_m" not in observed[2]
    np.testing.assert_array_equal(observed[3]["position_world_m"], states[0]["position_world_m"])
    assert observed[3]["linear_velocity_world_m_s"] is None
    np.testing.assert_allclose(observed[5]["linear_velocity_world_m_s"], [2, 0, 0])
    assert observed[-1]["position_age_s"] >= 0.06 - 1e-12
    assert "thrust_n" not in observed[-1]


def test_seeded_observations_and_unit_attitude():
    cfg = SensorCfg(position_std_m=0.01, attitude_std_rad=0.1, position_dropout=0.25)
    left, right = Measurements(cfg, 50, 9), Measurements(cfg, 50, 9)
    state = CpuROV(CFG).state()
    for i in range(30):
        state["time_s"] = i / 50
        a, b = left.update(state), right.update(state)
        assert a.keys() == b.keys()
        for key in a:
            np.testing.assert_equal(a[key], b[key])
        assert np.linalg.norm(a["quaternion_wxyz"]) == pytest.approx(1)


def test_reference_derivative_preview_and_startup():
    reference = Maneuver(phase_rad=0.7)
    p, v = reference.sample(0)
    np.testing.assert_array_equal(p, [0, 0, -3])
    np.testing.assert_array_equal(v, [0, 0, 0])
    for t in (0.4, 2.9, 3.1, 8.0):
        numeric = (reference.sample(t + 1e-5)[0] - reference.sample(t - 1e-5)[0]) / 2e-5
        np.testing.assert_allclose(reference.sample(t)[1], numeric, atol=1e-8)
    assert reference.preview([0, 1, 2])[0].shape == (3, 3)


def test_trial_applies_delay_keeps_disturbances_private_and_saves_metadata(tmp_path):
    observations = []

    def controller(obs, reference):
        observations.append(obs)
        return Command(0.5, 0.5, 0.02)

    settings = TrialCfg(
        duration_s=0.4,
        command_delay_s=0.04,
        rail_command_delay_s=0.06,
        pulses=(Pulse(0.1, 0.04, (0, 3, 0)),),
    )
    result = run_trial(CFG, settings, Maneuver(), controller, controller_name="constant-command")
    assert result.status == "completed"
    assert len(result.states) == 21
    np.testing.assert_array_equal(result.actions[1]["applied_motors"], [0, 0])
    np.testing.assert_array_equal(result.actions[2]["applied_motors"], [0.5, 0.5])
    assert [row["delayed_rail_command_m"] for row in result.actions[:5]] == [0.0] * 5
    assert result.actions[5]["delayed_rail_command_m"] == 0.02
    impulse = sum((a["push_world_n"] for a in result.actions), start=np.zeros(3)) / 50
    np.testing.assert_allclose(impulse, [0, 0.12, 0])
    assert all("push_world_n" not in obs and "current_world_m_s" not in obs for obs in observations)
    save_trial(result, tmp_path / "trial")
    assert (tmp_path / "trial" / "metadata.json").is_file()
    with pytest.raises(FileExistsError):
        save_trial(result, tmp_path / "trial")


def test_domain_failure_is_retained_not_reported_as_success():
    vehicle = replace(CFG, initial_position=(0.0, 0.0, -0.191))
    result = run_trial(
        vehicle,
        TrialCfg(duration_s=1, pulses=(Pulse(0, 1, (0, 0, 100)),)),
        Maneuver(),
        lambda obs, ref: Command(),
        controller_name="idle",
    )
    assert result.status == "domain_exit"
    assert result.failure
    assert result.metrics()["completed_duration_s"] < 1


def test_controller_cannot_inject_virtual_wrenches():
    with pytest.raises(ValueError, match="motors and carriage only"):
        run_trial(
            CFG,
            TrialCfg(duration_s=0.1),
            Maneuver(),
            lambda obs, ref: Command(wrench_body=(10, 0, 0, 0, 0, 0)),
            controller_name="bad",
        )
