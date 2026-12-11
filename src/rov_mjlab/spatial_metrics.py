"""Phase-aware metrics for time-indexed spatial references."""

import numpy as np

from .marine.thrusters import allocation_matrix


def evaluate(
    trial,
    horizontal_tolerance_m=0.10,
    vertical_tolerance_m=0.05,
    along_tolerance_m=0.10,
    gate_time_window_s=1.0,
):
    if (
        min(horizontal_tolerance_m, vertical_tolerance_m, along_tolerance_m, gate_time_window_s)
        <= 0
    ):
        raise ValueError("Tolerances must be positive")
    times = np.asarray([state["time_s"] for state in trial.states])
    positions = np.stack([state["position_world_m"] for state in trial.states])
    target, velocity = trial.reference.preview(times)
    error = positions - target
    speed = np.linalg.norm(velocity[:, :2], axis=1)
    tangent = np.zeros_like(velocity[:, :2])
    valid = speed > 1e-8
    tangent[valid] = velocity[valid, :2] / speed[valid, None]
    if np.any(valid):
        first = int(np.flatnonzero(valid)[0])
        tangent[:first] = tangent[first]
        previous = first
        for index in range(first + 1, len(times)):
            if valid[index]:
                previous = index
            else:
                tangent[index] = tangent[previous]
    else:
        raise ValueError("Reference must include horizontal motion")
    along = np.sum(error[:, :2] * tangent, axis=1)
    cross = error[:, 0] * (-tangent[:, 1]) + error[:, 1] * tangent[:, 0]
    phases = {}
    active = np.zeros(len(times), dtype=bool)
    for name, begin, end in trial.reference.phases:
        mask = (times >= begin) & (times <= end)
        if name.startswith(("turn_", "depth_")):
            active |= mask
        if not mask.any():
            continue
        phases[name] = {
            "vertical_rmse_m": float(np.sqrt(np.mean(error[mask, 2] ** 2))),
            "cross_track_rmse_m": float(np.sqrt(np.mean(cross[mask] ** 2))),
            "along_track_rmse_m": float(np.sqrt(np.mean(along[mask] ** 2))),
            "vertical_peak_m": float(np.max(np.abs(error[mask, 2]))),
            "cross_track_peak_m": float(np.max(np.abs(cross[mask]))),
            "along_track_peak_m": float(np.max(np.abs(along[mask]))),
            "vertical_end_error_m": float(error[np.flatnonzero(mask)[-1], 2]),
        }
    # Assess every sample after the first maneuver begins, including transitions
    # between maneuvers and the final recovery.
    maneuver_phases = [
        (begin, end)
        for name, begin, end in trial.reference.phases
        if name.startswith(("turn_", "depth_"))
    ]
    if maneuver_phases:
        active |= times >= min(begin for begin, _ in maneuver_phases)
    within = (
        (np.abs(cross) <= horizontal_tolerance_m)
        & (np.abs(along) <= along_tolerance_m)
        & (np.abs(error[:, 2]) <= vertical_tolerance_m)
    )
    completed = trial.status == "completed" and times[-1] >= trial.reference.duration_s - 1e-6
    timings = np.asarray(trial.computation_s)
    actions = trial.actions
    motors = np.asarray([row["applied_motors"] for row in actions])
    rail = np.asarray([state.get("rail_position_m", 0.0) for state in trial.states])
    rail_speed = np.asarray([state.get("rail_velocity_m_s", 0.0) for state in trial.states])
    rail_effort = np.asarray([state.get("rail_effort_n", 0.0) for state in trial.states])
    thrust = np.asarray([state.get("thrust_n", [0.0, 0.0]) for state in trial.states])
    action_times = np.asarray([row["time_s"] for row in actions])
    for name, begin, end in trial.reference.phases:
        if name not in phases:
            continue
        state_mask = (times >= begin) & (times <= end)
        action_mask = (action_times >= begin) & (action_times <= end)
        phases[name]["rail_limit_fraction"] = float(
            np.mean(
                (rail[state_mask] <= trial.vehicle.rail_range[0] + 1e-4)
                | (rail[state_mask] >= trial.vehicle.rail_range[1] - 1e-4)
            )
        )
        phases[name]["rail_peak_speed_m_s"] = float(np.max(np.abs(rail_speed[state_mask])))
        phases[name]["motor_saturation_fraction"] = (
            float(np.mean(np.abs(motors[action_mask]) >= 0.999)) if np.any(action_mask) else None
        )
    yaw_margin = None
    if getattr(trial.vehicle, "actuation_model", None) == "piecewise_static" and thrust.shape[
        1:
    ] == (2,):
        allocation = allocation_matrix(trial.vehicle)
        axial = allocation[0]
        if np.allclose(axial, 1.0):
            lower, upper = trial.vehicle.thrust_force_knots[0], trial.vehicle.thrust_force_knots[-1]
            total = np.sum(thrust, axis=1)
            left_low = np.maximum(lower, total - upper)
            left_high = np.minimum(upper, total - lower)
            yaw = thrust @ allocation[5]
            yaw_at_low = left_low * allocation[5, 0] + (total - left_low) * allocation[5, 1]
            yaw_at_high = left_high * allocation[5, 0] + (total - left_high) * allocation[5, 1]
            yaw_margin = np.minimum(
                np.maximum(yaw_at_low, yaw_at_high) - yaw, yaw - np.minimum(yaw_at_low, yaw_at_high)
            )
    diagnostics = [row for row in trial.controller_log if not row.get("safe_hold", False)]
    controller_saturation = {}
    for key in ("surge_saturated", "yaw_saturated", "rail_saturated"):
        available = [bool(row[key]) for row in diagnostics if key in row]
        controller_saturation[key + "_fraction"] = float(np.mean(available)) if available else None
    pulses = []
    for pulse in trial.settings.pulses:
        end = pulse.start_s + pulse.duration_s
        after = times >= end
        recovery = None
        if np.any(after):
            # Require remaining within tolerance for one second.
            for index in np.flatnonzero(after & within):
                window = (times >= times[index]) & (times <= times[index] + 1.0)
                if times[-1] >= times[index] + 1.0 and np.all(within[window]):
                    recovery = float(times[index] - end)
                    break
        pulses.append(
            {
                "start_s": pulse.start_s,
                "end_s": end,
                "recovery_s": recovery,
                "post_pulse_peak_error_m": float(np.max(np.linalg.norm(error[after], axis=1)))
                if np.any(after)
                else None,
            }
        )
    gates = []
    for name, begin, end in trial.reference.phases:
        if not name.startswith(("turn_", "depth_")):
            continue
        gate_position, gate_velocity = trial.reference.sample(end)
        norm = np.linalg.norm(gate_velocity[:2])
        if norm < 1e-8:
            continue
        normal = gate_velocity[:2] / norm
        signed = (positions[:, :2] - gate_position[:2]) @ normal
        crossing = None
        for index in range(1, len(times)):
            if signed[index - 1] <= 0 <= signed[index] and signed[index] > signed[index - 1]:
                fraction = -signed[index - 1] / (signed[index] - signed[index - 1])
                crossing_time = times[index - 1] + fraction * (times[index] - times[index - 1])
                if abs(crossing_time - end) <= gate_time_window_s:
                    point = positions[index - 1] + fraction * (
                        positions[index] - positions[index - 1]
                    )
                    lateral = abs(np.dot(point[:2] - gate_position[:2], [-normal[1], normal[0]]))
                    vertical_error = abs(point[2] - gate_position[2])
                    crossing = (float(crossing_time), float(lateral), float(vertical_error))
                    if lateral <= horizontal_tolerance_m and vertical_error <= vertical_tolerance_m:
                        break
        gates.append(
            {
                "name": name,
                "scheduled_time_s": float(end),
                "crossing_time_s": crossing[0] if crossing else None,
                "lateral_error_m": crossing[1] if crossing else None,
                "vertical_error_m": crossing[2] if crossing else None,
                "within_tolerance": bool(
                    crossing
                    and crossing[1] <= horizontal_tolerance_m
                    and crossing[2] <= vertical_tolerance_m
                ),
            }
        )
    return {
        "completed": bool(completed),
        # The original tracking_success uses a maneuver-onward window. Keep it
        # for reproducibility, and report the stricter full-episode definition separately.
        "corridor_all_time": bool(
            np.all(
                (np.abs(cross) <= horizontal_tolerance_m)
                & (np.abs(error[:, 2]) <= vertical_tolerance_m)
            )
        ),
        "corridor_violation_fraction_all_time": float(
            np.mean(
                (np.abs(cross) > horizontal_tolerance_m)
                | (np.abs(error[:, 2]) > vertical_tolerance_m)
            )
        ),
        "confirmation_success": bool(
            completed
            and np.all(
                (np.abs(cross) <= horizontal_tolerance_m)
                & (np.abs(error[:, 2]) <= vertical_tolerance_m)
            )
            and bool(gates)
            and all(gate["within_tolerance"] for gate in gates)
        ),
        "solver_timing_s": {
            key: {
                "count": len(values),
                "p95": float(np.quantile(values, 0.95)) if values else None,
                "max": float(max(values)) if values else None,
            }
            for key in ("solver_s", "quadratic_s")
            for values in [[float(row[key]) for row in diagnostics if key in row]]
        },
        "tracking_success": bool(
            completed and np.all(within[active]) and all(gate["within_tolerance"] for gate in gates)
        ),
        "horizontal_tolerance_m": horizontal_tolerance_m,
        "vertical_tolerance_m": vertical_tolerance_m,
        "along_tolerance_m": along_tolerance_m,
        "gate_time_window_s": gate_time_window_s,
        "overlap": trial.reference.overlap(),
        "controller_p95_s": float(np.quantile(timings, 0.95)) if timings.size else None,
        "controller_p99_s": float(np.quantile(timings, 0.99)) if timings.size else None,
        "deadline_misses": int(np.sum(timings > 1 / trial.vehicle.control_hz)),
        "motor_saturation_fraction": float(np.mean(np.abs(motors) >= 0.999))
        if motors.size
        else None,
        "motor_command_squared_mean": float(np.mean(motors**2)) if motors.size else None,
        "rail_total_travel_m": float(np.sum(np.abs(np.diff(rail)))),
        "rail_peak_speed_m_s": float(np.max(np.abs(rail_speed))),
        "rail_peak_effort_n": float(np.max(np.abs(rail_effort))),
        "rail_limit_fraction": float(
            np.mean(
                (rail <= trial.vehicle.rail_range[0] + 1e-4)
                | (rail >= trial.vehicle.rail_range[1] - 1e-4)
            )
        ),
        "peak_abs_thrust_n": float(np.max(np.abs(thrust))),
        "minimum_yaw_margin_nm": float(np.min(yaw_margin)) if yaw_margin is not None else None,
        "motor_command_total_variation": float(np.sum(np.abs(np.diff(motors, axis=0))))
        if len(motors) > 1
        else 0.0,
        "controller_saturation": controller_saturation,
        "pulse_recovery": pulses,
        "peak_absolute_error_m": float(np.max(np.linalg.norm(error, axis=1))),
        "phases": phases,
        "gates": gates,
        "note": "Along-track and cross-track use the horizontal reference tangent.",
    }
