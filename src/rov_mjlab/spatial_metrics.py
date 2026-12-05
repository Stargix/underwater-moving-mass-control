"""Phase-aware metrics for time-indexed spatial references."""
import numpy as np


def evaluate(trial, horizontal_tolerance_m=0.10, vertical_tolerance_m=0.05, along_tolerance_m=0.10):
    if min(horizontal_tolerance_m, vertical_tolerance_m, along_tolerance_m) <= 0:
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
    cross = error[:, 0]*(-tangent[:, 1]) + error[:, 1]*tangent[:, 0]
    phases = {}
    active = np.zeros(len(times), dtype=bool)
    for name, begin, end in trial.reference.phases:
        mask = (times >= begin) & (times <= end)
        if name.startswith(("turn_", "depth_")):
            active |= mask
        if not mask.any():
            continue
        phases[name] = {
            "vertical_rmse_m": float(np.sqrt(np.mean(error[mask, 2]**2))),
            "cross_track_rmse_m": float(np.sqrt(np.mean(cross[mask]**2))),
            "along_track_rmse_m": float(np.sqrt(np.mean(along[mask]**2))),
            "vertical_peak_m": float(np.max(np.abs(error[mask, 2]))),
        }
    # Assess every sample after the first maneuver begins, including transitions
    # between maneuvers and the final recovery.
    maneuver_phases = [(begin, end) for name, begin, end in trial.reference.phases
                       if name.startswith(("turn_", "depth_"))]
    if maneuver_phases:
        active |= times >= min(begin for begin, _ in maneuver_phases)
    within = ((np.abs(cross) <= horizontal_tolerance_m) &
              (np.abs(along) <= along_tolerance_m) &
              (np.abs(error[:, 2]) <= vertical_tolerance_m))
    completed = trial.status == "completed" and times[-1] >= trial.reference.duration_s - 1e-6
    timings = np.asarray(trial.computation_s)
    actions = trial.actions
    motors = np.asarray([row["applied_motors"] for row in actions])
    rail = np.asarray([state.get("rail_position_m", 0.0) for state in trial.states])
    gates = []
    for name, begin, end in trial.reference.phases:
        if not name.startswith(("turn_", "depth_")):
            continue
        index = int(np.argmin(np.abs(times - end)))
        gates.append({
            "name": name,
            "scheduled_time_s": float(end),
            "sample_time_s": float(times[index]),
            "within_tolerance": bool(times[-1] >= end and within[index]),
        })
    return {
        "completed": bool(completed),
        "tracking_success": bool(completed and np.all(within[active])
                                 and all(gate["within_tolerance"] for gate in gates)),
        "horizontal_tolerance_m": horizontal_tolerance_m,
        "vertical_tolerance_m": vertical_tolerance_m,
        "along_tolerance_m": along_tolerance_m,
        "overlap": trial.reference.overlap(),
        "controller_p95_s": float(np.quantile(timings, .95)) if timings.size else None,
        "controller_p99_s": float(np.quantile(timings, .99)) if timings.size else None,
        "deadline_misses": int(np.sum(timings > 1 / trial.vehicle.control_hz)),
        "motor_saturation_fraction": float(np.mean(np.abs(motors) >= .999)) if motors.size else None,
        "motor_command_squared_mean": float(np.mean(motors ** 2)) if motors.size else None,
        "rail_total_travel_m": float(np.sum(np.abs(np.diff(rail)))),
        "peak_absolute_error_m": float(np.max(np.linalg.norm(error, axis=1))),
        "phases": phases,
        "gates": gates,
        "note": "Along-track and cross-track use the horizontal reference tangent.",
    }
