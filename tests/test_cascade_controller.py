import numpy as np
import pytest

from rov_mjlab.controllers import CascadeController
from rov_mjlab.experiments import TrialCfg, run_trial
from rov_mjlab.params import load_config
from rov_mjlab.references import StraightDepthManeuver
from rov_mjlab.scenarios import Command

CFG = load_config("configs/thibault_rov_provisional.yaml")


def test_vectorized_vertical_force_matches_planar_model():
    controller = CascadeController(CFG)
    angles = np.linspace(-controller.max_pitch_rad, controller.max_pitch_rad, 257)
    for forward_speed, vertical_speed, forward_accel, vertical_accel in [
        (0.18, -0.03, 0.01, 0.005), (0.0, 0.0, 0.0, 0.0), (0.2, 0.04, -0.02, -0.01)
    ]:
        velocity = np.sin(angles) * forward_speed + np.cos(angles) * vertical_speed
        acceleration = np.sin(angles) * forward_accel + np.cos(angles) * vertical_accel
        buoyancy = (CFG.water_density * CFG.volume - CFG.mass) * CFG.gravity
        vectorized = ((CFG.mass + CFG.added_mass[2]) * acceleration
                      + CFG.drag_linear_v[2] * velocity
                      + CFG.drag_quadratic_v[2] * np.abs(velocity) * velocity
                      - np.cos(angles) * buoyancy)
        reference = [controller._planar_force(forward_speed, vertical_speed,
                     np.array([forward_accel, vertical_accel]), angle)[1] for angle in angles]
        np.testing.assert_allclose(vectorized, reference, atol=1e-12)


def test_initial_dive_reference_has_analytic_velocity_and_acceleration():
    reference = StraightDepthManeuver()
    assert reference.sample(0.0)[0].tolist() == [0.0, 0.0, -3.0]
    np.testing.assert_allclose(reference.sample(0.0)[1], np.zeros(3))
    np.testing.assert_allclose(reference.sample(30.0)[0], [4.86, 0.0, -3.12])
    for time_s in (0.4, 5.99, 6.0, 7.0, 8.0, 17.0, 26.0, 29.0):
        epsilon = 1e-4
        position_before = reference.sample(time_s - epsilon)[0]
        position_after = reference.sample(time_s + epsilon)[0]
        numerical_velocity = (position_after - position_before) / (2 * epsilon)
        np.testing.assert_allclose(reference.sample(time_s)[1], numerical_velocity, atol=2e-7)
        velocity_before = reference.sample(time_s - epsilon)[1]
        velocity_after = reference.sample(time_s + epsilon)[1]
        numerical_acceleration = (velocity_after - velocity_before) / (2 * epsilon)
        np.testing.assert_allclose(
            reference.acceleration(time_s), numerical_acceleration, atol=3e-6
        )


def test_initial_dive_reference_rejects_inconsistent_phase_times():
    with pytest.raises(ValueError, match="finish before"):
        StraightDepthManeuver(descent_start_s=20.0, descent_duration_s=18.0)


def test_cascade_allocation_respects_motor_force_box_and_surge_priority():
    controller = CascadeController(CFG)
    commands, motor_forces, achieved = controller._allocate(7.1, 0.7)
    assert len(commands) == len(motor_forces) == 2
    assert np.all(np.asarray(commands) >= -1) and np.all(np.asarray(commands) <= 1)
    assert np.all(motor_forces >= controller.force_limits_n[0] - 1e-9)
    assert np.all(motor_forces <= controller.force_limits_n[1] + 1e-9)
    np.testing.assert_allclose(achieved, [7.1, 0.7], atol=1e-9)

    _, motor_forces, achieved = controller._allocate(100.0, 10.0)
    assert np.allclose(motor_forces, controller.force_limits_n[1])
    assert achieved[0] == pytest.approx(2 * controller.force_limits_n[1])
    assert achieved[1] == pytest.approx(0.0)


def test_cascade_trial_uses_measurements_and_saves_controller_diagnostics():
    reference = StraightDepthManeuver(start_position_world_m=CFG.initial_position)
    controller = CascadeController(CFG)
    trial = run_trial(
        CFG,
        TrialCfg(duration_s=1.0),
        reference,
        controller,
        controller_name="cascade-test",
    )
    assert trial.status == "completed"
    assert trial.controller_parameters == controller.parameters
    assert len(trial.controller_log) == len(trial.actions)
    metrics = trial.metrics()
    assert metrics["position_rmse_z_m"] >= 0
    assert metrics["tracking_success"] is None
    assert "acceleration" in metrics["phase_metrics"]
    assert "surge_allocated_n" in trial.controller_log[-1]
    assert "current_world_m_s" not in trial.observations[0]
    assert "push_world_n" not in trial.observations[0]


def test_fixed_computation_latency_is_in_command_path_and_tolerance_is_explicit():
    command = Command(left=0.2, right=0.2)
    trial = run_trial(
        CFG,
        TrialCfg(
            duration_s=1.0,
            computation_latency_s=2 / CFG.control_hz,
            tracking_tolerance_m=10.0,
        ),
        StraightDepthManeuver(start_position_world_m=CFG.initial_position),
        lambda _observation, _reference: command,
        controller_name="fixed-command-latency-test",
    )

    np.testing.assert_allclose(trial.actions[0]["applied_motors"], [0.0, 0.0])
    np.testing.assert_allclose(trial.actions[1]["applied_motors"], [0.0, 0.0])
    np.testing.assert_allclose(trial.actions[2]["applied_motors"], [0.2, 0.2])
    assert trial.metrics()["tracking_success"] is False


def test_cascade_fails_safe_on_missing_or_nonfinite_encoder_data():
    controller = CascadeController(CFG)
    command = controller({"time_s": 0.0, "rail_position_m": float("nan")}, StraightDepthManeuver())
    assert command.left == 0.0 and command.right == 0.0
    assert command.rail_position == 0.0
    assert controller.last_diagnostics["safe_hold"] is True
