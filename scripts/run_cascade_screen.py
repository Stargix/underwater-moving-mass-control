"""Run the fixed cascade baseline across benchmark cases and sensor-noise seeds."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
from dataclasses import replace
from datetime import UTC, datetime
from itertools import product
from pathlib import Path

from rov_mjlab.controllers import CascadeController
from rov_mjlab.experiments import Pulse, TrialCfg, grid_aligned_duration, run_trial, save_trial
from rov_mjlab.params import load_config
from rov_mjlab.references import (
    COORDINATION_CASES,
    MANEUVER_BENCHMARK_CASES,
    ManeuverBenchmark,
    RetimedManeuver,
    make_coordination_benchmark,
    make_maneuver_benchmark,
)
from rov_mjlab.sensors import SensorCfg


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/thibault_rov_provisional.yaml")
    parser.add_argument(
        "--plant-config", help="Optional perturbed plant profile; controllers use --config"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=MANEUVER_BENCHMARK_CASES,
    )
    parser.add_argument("--position-noise", type=float, default=0.0, metavar="M")
    parser.add_argument("--attitude-noise", type=float, default=0.0, metavar="RAD")
    parser.add_argument("--encoder-noise", type=float, default=0.0, metavar="M")
    parser.add_argument("--position-delay", type=float, default=0.0, metavar="S")
    parser.add_argument("--command-delay", type=float, default=0.0, metavar="S")
    parser.add_argument("--computation-latency", type=float, default=0.0, metavar="S")
    parser.add_argument("--success-tolerance", type=float, metavar="M")
    parser.add_argument("--turn-duration", type=float, default=8.0, metavar="S")
    parser.add_argument("--depth-duration", type=float, default=8.0, metavar="S")
    parser.add_argument(
        "--turn-angles", type=float, nargs="+", metavar="DEG",
        help="Use the coordination protocol and vary turn angle at fixed duration",
    )
    parser.add_argument(
        "--separation", type=float, metavar="S",
        help="Gap between turn and depth profiles in the coordination protocol (default: 4 s)",
    )
    parser.add_argument(
        "--rail-delays", type=float, nargs="+", metavar="S",
        help="Sweep extra delay on the plant's carriage command only",
    )
    parser.add_argument(
        "--speeds", type=float, nargs="+", metavar="M/S",
        help="Nominal horizontal speeds for the same spatial trajectories",
    )
    parser.add_argument(
        "--depth-distance",
        type=float,
        metavar="M",
        help="Override the depth change per transition in cases with vertical motion",
    )
    parser.add_argument(
        "--controller-factory",
        metavar="MODULE:CALLABLE",
        help="Optional second controller factory taking the vehicle config",
    )
    parser.add_argument(
        "--current",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.0),
        metavar=("X", "Y", "Z"),
        help="Uniform current in world coordinates (m/s)",
    )
    parser.add_argument(
        "--pulse",
        type=float,
        nargs=5,
        action="append",
        default=[],
        metavar=("START", "DURATION", "FX", "FY", "FZ"),
        help="External force pulse in world coordinates (s, s, N, N, N)",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    speeds = args.speeds if args.speeds is not None else [None]
    rail_delays = args.rail_delays if args.rail_delays is not None else [0.0]
    coordination = args.turn_angles is not None
    if args.cases is None:
        args.cases = COORDINATION_CASES if coordination else MANEUVER_BENCHMARK_CASES
    if coordination:
        if any(case not in COORDINATION_CASES for case in args.cases):
            parser.error("--turn-angles supports depth-only, turn-only, and the two combined cases.")
        if (
            any(not math.isfinite(angle) or angle <= 0 for angle in args.turn_angles)
            or len(set(args.turn_angles)) != len(args.turn_angles)
        ):
            parser.error("Turn angles must be finite, positive, and unique.")
    if args.separation is not None and (
        not coordination or not math.isfinite(args.separation) or args.separation < 0
    ):
        parser.error("--separation requires --turn-angles and a finite, nonnegative gap.")
    separation = args.separation if args.separation is not None else 4.0
    if args.speeds is not None and (
        any(not math.isfinite(speed) or speed <= 0 for speed in args.speeds)
        or len(set(args.speeds)) != len(args.speeds)
    ):
        parser.error("Speeds must be finite, positive, and unique.")
    if any(
        not math.isfinite(duration) or duration <= 0
        for duration in (args.turn_duration, args.depth_duration)
    ):
        parser.error("Turn and depth durations must be finite and positive.")
    if args.depth_distance is not None and (
        not math.isfinite(args.depth_distance) or args.depth_distance <= 0
    ):
        parser.error("Depth distance must be finite and positive.")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique because each seed/case pair writes one trial directory.")
    if len(set(args.cases)) != len(args.cases):
        parser.error("Cases must be unique because each seed/case pair writes one trial directory.")
    if len(set(args.seeds)) > 1 and not any(
        (args.position_noise, args.attitude_noise, args.encoder_noise)
    ):
        parser.error(
            "Multiple seeds require nonzero sensor noise; otherwise trials repeat identically."
        )

    vehicle = load_config(args.config)
    plant = load_config(args.plant_config) if args.plant_config else vehicle
    for delay in rail_delays:
        ticks = delay * plant.control_hz
        if (
            not math.isfinite(ticks) or ticks < 0
            or not math.isclose(ticks, round(ticks), rel_tol=0, abs_tol=1e-9)
        ):
            parser.error("Rail delays must be nonnegative and aligned to the plant control grid.")
    if len(set(rail_delays)) != len(rail_delays):
        parser.error("Rail delays must be unique.")
    if any(rail_delays) and not plant.moving_mass:
        parser.error("A rail delay requires a plant with a moving mass.")
    references = {}
    for case in args.cases:
        if coordination:
            # The isolated depth reference has no turn to vary.
            angles = args.turn_angles[:1] if case == "depth-only" else args.turn_angles
            for angle in angles:
                references[(case, None if case == "depth-only" else angle)] = (
                    make_coordination_benchmark(
                        case,
                        tuple(plant.initial_position),
                        turn_angle_rad=math.radians(angle),
                        turn_duration_s=args.turn_duration,
                        depth_duration_s=args.depth_duration,
                        depth_distance_m=0.25 if args.depth_distance is None else args.depth_distance,
                        separation_s=separation,
                    )
                )
            continue
        reference = make_maneuver_benchmark(case, tuple(plant.initial_position))
        if isinstance(reference, ManeuverBenchmark):
            depth_start = reference.depth_start_s
            if case == "combined-separated":
                depth_start = reference.turn_start_s + args.turn_duration
            elif case == "combined-partial":
                depth_start = reference.turn_start_s + args.turn_duration / 4
            # Use a common end time for the entire primitive family and leave
            # at least six seconds after the latest active phase before braking.
            stop_start = max(
                reference.deceleration_start_s,
                reference.turn_start_s + args.turn_duration + args.depth_duration + 6,
                10 + 2 * args.depth_duration + 6,
            )
            reference = replace(
                reference,
                turn_duration_s=args.turn_duration,
                depth_duration_s=args.depth_duration,
                depth_start_s=depth_start,
                depth_distance_m=(
                    args.depth_distance
                    if args.depth_distance is not None and reference.depth_distance_m
                    else reference.depth_distance_m
                ),
                deceleration_start_s=stop_start,
                duration_s=stop_start + reference.deceleration_duration_s,
            )
        references[(case, None)] = reference
    controllers = [("cascade", CascadeController)]
    if args.controller_factory:
        module, separator, name = args.controller_factory.partition(":")
        if not separator or not module or not name:
            parser.error("Controller factory must be MODULE:CALLABLE")
        factory = getattr(importlib.import_module(module), name)
        if not callable(factory):
            parser.error("Controller factory must be callable")
        controllers.append(("candidate", factory))
    pulses = tuple(
        Pulse(start, duration, (fx, fy, fz)) for start, duration, fx, fy, fz in args.pulse
    )
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    root = args.output or Path("outputs") / "cascade_screen" / stamp
    root.mkdir(parents=True, exist_ok=False)
    settings = {
        "seeds": args.seeds,
        "cases": args.cases,
        "turn_angles_deg": args.turn_angles,
        "separation_s": separation if coordination else None,
        "rail_delays_s": rail_delays,
        "reference_speeds_m_s": args.speeds,
        "speed_protocol": "uniform time scaling of each fixed spatial reference",
        "position_noise_m": args.position_noise,
        "attitude_noise_rad": args.attitude_noise,
        "encoder_noise_m": args.encoder_noise,
        "position_delay_s": args.position_delay,
        "command_delay_s": args.command_delay,
        "computation_latency_s": args.computation_latency,
        "tracking_tolerance_m": args.success_tolerance,
        "turn_duration_s": args.turn_duration,
        "depth_duration_s": args.depth_duration,
        "depth_distance_override_m": args.depth_distance,
        "vehicle_config": str(Path(args.config)),
        "plant_config": args.plant_config or args.config,
        "controller_factory": args.controller_factory,
        "current_world_m_s": args.current,
        "pulses": args.pulse,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (root / "screen.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    rows = []
    paired = []
    sensors = SensorCfg(
        position_delay_s=args.position_delay,
        position_std_m=args.position_noise,
        attitude_std_rad=args.attitude_noise,
        encoder_std_m=args.encoder_noise,
    )
    for seed, (case, angle), speed, rail_delay in product(
        args.seeds, references, speeds, rail_delays
    ):
        base = references[(case, angle)]
        reference = base
        case_dir = root / f"seed_{seed}" / case
        if angle is not None:
            case_dir /= f"turn_{angle}"
        if speed is not None:
            reference = RetimedManeuver(reference, speed)
            case_dir /= f"speed_{speed}"
        if args.rail_delays is not None:
            case_dir /= f"rail_delay_{rail_delay}"
        condition = {
            "seed": seed,
            "case": case,
            "reference_speed_m_s": reference.forward_speed_m_s,
            "reference_duration_s": reference.duration_s,
            "reference_turn_angle_deg": (
                math.degrees(base.turn_angle_rad) if isinstance(base, ManeuverBenchmark) else None
            ),
            "rail_command_delay_s": rail_delay,
        }
        settings = TrialCfg(
            duration_s=grid_aligned_duration(reference.duration_s, plant.control_hz),
            seed=seed,
            sensors=sensors,
            command_delay_s=args.command_delay,
            computation_latency_s=args.computation_latency,
            tracking_tolerance_m=args.success_tolerance,
            current_world_m_s=tuple(args.current),
            pulses=pulses,
            rail_command_delay_s=rail_delay,
        )
        matched = {}
        for controller_name, factory in controllers:
            trial = run_trial(plant, settings, reference, factory(vehicle),
                              controller_name=controller_name)
            save_trial(trial, case_dir / controller_name)
            metrics = trial.metrics()
            matched[controller_name] = metrics
            rows.append({**condition, "controller": controller_name, **metrics})
        if len(controllers) == 2:
            left, right = matched["cascade"], matched["candidate"]
            valid = left["status"] == right["status"] == "completed"
            left_depth = left.get("depth_tracking_rmse_m")
            right_depth = right.get("depth_tracking_rmse_m")
            paired.append(
                {
                    **condition,
                    "both_completed": valid,
                    "cascade_tracking_success": left["tracking_success"],
                    "candidate_tracking_success": right["tracking_success"],
                    "candidate_minus_cascade_rmse_m": (
                        right["position_rmse_m"] - left["position_rmse_m"] if valid else None
                    ),
                    "candidate_minus_cascade_depth_rmse_m": (
                        right_depth - left_depth
                        if valid and left_depth is not None and right_depth is not None else None
                    ),
                }
            )
    columns = sorted({key for row in rows for key in row})
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    if paired:
        with (root / "paired.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(paired[0]))
            writer.writeheader()
            writer.writerows(paired)
    print(f"Saved {len(rows)} controller trials to {root}")
    return 0 if all(row["status"] == "completed" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
