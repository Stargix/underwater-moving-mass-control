"""Pre-control checks for a configured vehicle profile; no controller is run."""

from __future__ import annotations

from itertools import product

import numpy as np

from .marine.thrusters import allocation_matrix
from .params import ROVCfg
from .references import Maneuver


def preflight_report(cfg: ROVCfg, raw: dict) -> dict:
    """Summarize model assumptions, direct actuation authority and hardware gates."""
    positions = np.asarray([thruster.position for thruster in cfg.thrusters])
    directions = np.asarray([thruster.direction for thruster in cfg.thrusters])
    wrench_map = allocation_matrix(cfg)
    direct_rank = int(np.linalg.matrix_rank(wrench_map))
    start_position = np.asarray(cfg.initial_position)
    reference_start, _ = Maneuver().sample(0.0)
    start_error = float(np.linalg.norm(start_position - reference_start))

    if cfg.actuation_model == "piecewise_static":
        force_limits = (cfg.thrust_force_knots[0], cfg.thrust_force_knots[-1])
    else:
        from .marine.thrusters import target_force

        force_limits = tuple(float(x) for x in target_force(np.array([-1.0, 1.0]), cfg))

    corner_wrenches = [
        wrench_map @ np.asarray(forces)
        for forces in product(force_limits, repeat=len(cfg.thrusters))
    ]
    corner_wrenches = np.asarray(corner_wrenches)
    electrical = raw.get("electrical", {})
    battery = electrical.get("battery", {})
    thruster = electrical.get("thruster", {})
    voltage_gap = None
    voltage_gate = "not specified; confirm before powering hardware"
    if battery.get("fully_charged_voltage_v") and thruster.get("specified_max_voltage_v"):
        voltage_gap = float(
            battery["fully_charged_voltage_v"] - thruster["specified_max_voltage_v"]
        )
        voltage_gate = (
            "open: battery maximum exceeds thruster rating"
            if voltage_gap > 0 and not thruster.get("voltage_compatibility_confirmed", False)
            else "confirmed by profile owner"
        )

    return {
        "status": "profile_loaded_not_calibrated",
        "profile": cfg.provenance.get("vehicle", "unspecified"),
        "profile_status": cfg.provenance.get("status", "unspecified"),
        "vehicle": {
            "mass_kg": cfg.mass,
            "moving_mass_kg": cfg.moving_mass,
            "displaced_volume_m3": cfg.volume,
            "net_buoyancy_equivalent_kg": cfg.water_density * cfg.volume - cfg.mass,
            "thruster_count": len(cfg.thrusters),
            "thruster_positions_body_m": positions.tolist(),
            "thruster_directions_body": directions.tolist(),
            "rail_range_m": list(cfg.rail_range),
            "reference_slew_m_s_assumption": cfg.rail_reference_slew_rate,
            "full_stroke_reference_slew_time_s": (
                (cfg.rail_range[1] - cfg.rail_range[0]) / cfg.rail_reference_slew_rate
                if cfg.moving_mass
                else None
            ),
        },
        "direct_actuation": {
            "wrench_map_rank": direct_rank,
            "wrench_coordinates": ["surge_x", "sway_y", "heave_z", "roll", "pitch", "yaw"],
            "max_corner_surge_n": float(np.max(np.abs(corner_wrenches[:, 0]))),
            "max_corner_yaw_nm": float(np.max(np.abs(corner_wrenches[:, 5]))),
            "direct_heave": bool(np.any(np.abs(wrench_map[2]) > 1e-12)),
            "interpretation": (
                "Thrusters directly command surge and yaw; pitch is indirect through the rail, "
                "and heave requires body pitch. There is no direct sway or heave actuator."
            ),
        },
        "default_reference_start": {
            "vehicle_position_world_m": start_position.tolist(),
            "reference_position_world_m": reference_start.tolist(),
            "position_mismatch_m": start_error,
            "matches_within_1cm": start_error <= 0.01,
        },
        "hardware_gates": {
            "battery_fully_charged_v": battery.get("fully_charged_voltage_v"),
            "thruster_max_v": thruster.get("specified_max_voltage_v"),
            "voltage_excess_v": voltage_gap,
            "voltage_status": voltage_gate,
            "rail_position_feedback": "confirm encoder integration or document homed step-count estimate",
            "pool_tracking": "confirm external position-tracking setup and its latency/noise",
            "hydrodynamics": "measure/bound; inherited coefficients are a reference prior",
            "thruster_response": "measure forward/reverse force curves and response delay",
            "rail_response": "measure loaded step/reversal response, limits and missed steps",
        },
        "unmeasured_model_sources": {
            key: cfg.provenance.get(key)
            for key in (
                "hydrodynamic_coefficients_origin",
                "thruster_origin",
                "thruster_response_origin",
                "rail_actuator_origin",
                "inertia_origin",
                "buoyancy_center_origin",
            )
        },
        "control_implemented": False,
    }
