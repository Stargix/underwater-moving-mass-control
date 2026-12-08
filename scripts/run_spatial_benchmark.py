"""Run paired spatial-reference trials with configurable controller factories."""

import argparse
import importlib
import json
from pathlib import Path
from time import perf_counter, time_ns

from rov_mjlab.experiments import Pulse, TrialCfg, run_trial, save_trial
from rov_mjlab.params import load_config
from rov_mjlab.sensors import SensorCfg
from rov_mjlab.spatial_benchmark import factorial, isolated_factorial, suite
from rov_mjlab.spatial_metrics import evaluate
from rov_mjlab.spatial_variants import random_plant


def argument_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/thibault_rov_provisional.yaml")
    parser.add_argument(
        "--plant-config",
        action="append",
        help="Plant configuration. Repeat to compare model variants.",
    )
    parser.add_argument(
        "--random-plant-seeds",
        type=int,
        nargs="+",
        default=[],
        help="Add reproducible synthetic variants of the nominal model",
    )
    parser.add_argument(
        "--controller", action="append", required=True, help="Controller factory as module:callable"
    )
    parser.add_argument("--cases", nargs="+", default=["aligned"])
    parser.add_argument(
        "--include-isolated", action="store_true",
        help="Include matched turn-only and depth-only controls for each factorial case",
    )
    parser.add_argument(
        "--only-isolated", action="store_true",
        help="Run matched isolated controls without the combined factorial cases",
    )
    parser.add_argument("--turn-durations", nargs="+", type=float, default=[8.0])
    parser.add_argument("--depth-durations", nargs="+", type=float, default=[16.0])
    parser.add_argument("--depth-distance", type=float, default=0.25)
    parser.add_argument("--directions", type=int, nargs="+", choices=(-1, 1), default=[1])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7])
    parser.add_argument("--position-noise", type=float, default=0.0)
    parser.add_argument("--attitude-noise", type=float, default=0.0)
    parser.add_argument("--gyro-noise", type=float, default=0.0)
    parser.add_argument("--encoder-noise", type=float, default=0.0)
    parser.add_argument("--velocity-filter-s", type=float, default=0.15)
    parser.add_argument("--position-dropout", type=float, default=0.0)
    parser.add_argument("--position-delay", type=float, default=0.0)
    parser.add_argument("--attitude-delay", type=float, default=0.0)
    parser.add_argument("--encoder-delay", type=float, default=0.0)
    parser.add_argument("--command-delay", type=float, default=0.0)
    parser.add_argument("--computation-latency", type=float, default=0.0)
    parser.add_argument("--horizontal-tolerance", type=float, default=0.10)
    parser.add_argument("--vertical-tolerance", type=float, default=0.05)
    parser.add_argument("--along-tolerance", type=float, default=0.10)
    parser.add_argument("--gate-time-window", type=float, default=1.0)
    parser.add_argument("--current", type=float, nargs=3, default=(0, 0, 0))
    parser.add_argument("--pulse", type=float, nargs=5, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Skip completed trials in this output")
    return parser


def trial_settings(args):
    return json.loads(json.dumps({
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items() if key != "resume"
    }))


def check_saved_settings(args):
    settings = trial_settings(args)
    path = args.output / "settings.json"
    if path.exists():
        saved = json.loads(path.read_text())
        # Older runs used this estimator default before it became a CLI option.
        saved.setdefault("velocity_filter_s", 0.15)
        if saved != settings:
            different = sorted(key for key in saved.keys() | settings.keys()
                               if saved.get(key) != settings.get(key))
            raise ValueError(f"Saved settings differ in {args.output}: {', '.join(different)}")
    return settings


def main(argv=None, *, extra_references=None):
    parser = argument_parser()
    args = parser.parse_args(argv)
    references = suite()
    if extra_references is not None:
        references.update(extra_references)
    if set(args.cases) - references.keys():
        parser.error("Unknown reference case")
    if args.only_isolated and set(args.cases) - factorial().keys():
        parser.error("--only-isolated requires factorial cases")
    for label in (
        "cases",
        "seeds",
        "controller",
        "directions",
        "turn_durations",
        "depth_durations",
        "random_plant_seeds",
    ):
        values = getattr(args, label)
        if len(values) != len(set(values)):
            parser.error(f"{label} must contain unique values")
    if args.plant_config and len(args.plant_config) != len(set(args.plant_config)):
        parser.error("plant-config entries must be unique")
    settings = check_saved_settings(args)
    args.output.mkdir(parents=True, exist_ok=args.resume)
    settings_path = args.output / "settings.json"
    if not settings_path.exists():
        settings_path.write_text(json.dumps(settings, indent=2))
    summary = args.output / "summary.json"
    results = json.loads(summary.read_text()) if summary.exists() else []
    completed = {(r["case"], r["plant"], r["seed"], r["controller"]) for r in results}
    if len(completed) != len(results):
        parser.error(f"Duplicate trials in {summary}")
    vehicle = load_config(args.config)
    plant_paths = args.plant_config or [args.config]
    plants = [(str(path), load_config(path)) for path in plant_paths]
    plants.extend(
        (f"random_seed_{seed}", random_plant(vehicle, seed)) for seed in args.random_plant_seeds
    )
    cases = []
    for case in args.cases:
        if case in factorial():
            for turn_duration in args.turn_durations:
                for depth_duration in args.depth_durations:
                    for direction in args.directions:
                        name = (
                            f"{case}_turn{turn_duration:g}_depth{depth_duration:g}_dir{direction}"
                        )
                        ref = factorial(
                            turn_duration,
                            depth_duration,
                            args.depth_distance,
                            turn_direction=direction,
                        )[case]
                        if not args.only_isolated:
                            cases.append((name, ref))
                        if args.include_isolated or args.only_isolated:
                            controls = isolated_factorial(
                                turn_duration, depth_duration, args.depth_distance,
                                turn_direction=direction,
                            )
                            for suffix in ("turn_only", "depth_only"):
                                control = controls[f"{case}_{suffix}"]
                                cases.append((f"{name}_{suffix}", control))
        else:
            cases.append((case, references[case]))
    for case, reference in cases:
        for plant_index, (plant_path, plant) in enumerate(plants):
            for seed in args.seeds:
                for index, spec in enumerate(args.controller):
                    if (case, plant_path, seed, spec) in completed:
                        continue
                    directory = args.output / case / f"plant_{plant_index}" / str(seed) / str(index)
                    if directory.exists():
                        # Preserve files written before an interrupted summary update.
                        backup = args.output / ".interrupted" / str(time_ns())
                        backup.parent.mkdir(exist_ok=True)
                        directory.rename(backup)
                    started = perf_counter()
                    module, name = spec.split(":", 1)
                    factory = getattr(importlib.import_module(module), name)
                    trial = run_trial(
                        plant,
                        TrialCfg(
                            duration_s=reference.duration_s,
                            seed=seed,
                            sensors=SensorCfg(
                                position_std_m=args.position_noise,
                                attitude_std_rad=args.attitude_noise,
                                gyro_std_rad_s=args.gyro_noise,
                                encoder_std_m=args.encoder_noise,
                                velocity_filter_s=args.velocity_filter_s,
                                position_dropout=args.position_dropout,
                                position_delay_s=args.position_delay,
                                attitude_delay_s=args.attitude_delay,
                                encoder_delay_s=args.encoder_delay,
                            ),
                            command_delay_s=args.command_delay,
                            computation_latency_s=args.computation_latency,
                            current_world_m_s=tuple(args.current),
                            pulses=tuple(
                                Pulse(start, duration, (x, y, z))
                                for start, duration, x, y, z in args.pulse
                            ),
                        ),
                        reference,
                        factory(vehicle),
                        controller_name=spec,
                    )
                    metrics = evaluate(
                        trial,
                        args.horizontal_tolerance,
                        args.vertical_tolerance,
                        args.along_tolerance,
                        args.gate_time_window,
                    )
                    save_trial(trial, directory)
                    (directory / "spatial_metrics.json").write_text(json.dumps(metrics, indent=2))
                    results.append(
                        {
                            "case": case,
                            "plant": plant_path,
                            "seed": seed,
                            "controller": spec,
                            "metrics": metrics,
                            "wall_seconds": perf_counter() - started,
                        }
                    )
                    temporary = args.output / "summary.json.tmp"
                    temporary.write_text(json.dumps(results, indent=2))
                    temporary.replace(summary)


if __name__ == "__main__":
    main()
