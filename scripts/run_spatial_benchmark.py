"""Run paired spatial-reference trials with configurable controller factories."""
import argparse
import importlib
import json
from pathlib import Path

from rov_mjlab.experiments import Pulse, TrialCfg, run_trial, save_trial
from rov_mjlab.params import load_config
from rov_mjlab.sensors import SensorCfg
from rov_mjlab.spatial_benchmark import factorial, suite
from rov_mjlab.spatial_metrics import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/thibault_rov_provisional.yaml")
    parser.add_argument("--plant-config")
    parser.add_argument("--controller", action="append", required=True,
                        help="Controller factory as module:callable")
    parser.add_argument("--cases", nargs="+", default=["aligned"])
    parser.add_argument("--turn-durations", nargs="+", type=float, default=[8.0])
    parser.add_argument("--depth-durations", nargs="+", type=float, default=[16.0])
    parser.add_argument("--depth-distance", type=float, default=0.25)
    parser.add_argument("--directions", type=int, nargs="+", choices=(-1, 1), default=[1])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7])
    parser.add_argument("--position-noise", type=float, default=0.0)
    parser.add_argument("--position-delay", type=float, default=0.0)
    parser.add_argument("--command-delay", type=float, default=0.0)
    parser.add_argument("--computation-latency", type=float, default=0.0)
    parser.add_argument("--horizontal-tolerance", type=float, default=0.10)
    parser.add_argument("--vertical-tolerance", type=float, default=0.05)
    parser.add_argument("--along-tolerance", type=float, default=0.10)
    parser.add_argument("--current", type=float, nargs=3, default=(0, 0, 0))
    parser.add_argument("--pulse", type=float, nargs=5, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    references = suite()
    if set(args.cases) - references.keys():
        parser.error("Unknown reference case")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "settings.json").write_text(json.dumps({
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }, indent=2))
    vehicle = load_config(args.config)
    plant = load_config(args.plant_config or args.config)
    results = []
    cases = []
    for case in args.cases:
        if case in factorial():
            for turn_duration in args.turn_durations:
                for depth_duration in args.depth_durations:
                    for direction in args.directions:
                        name = (f"{case}_turn{turn_duration:g}_depth{depth_duration:g}"
                                f"_dir{direction}")
                        ref = factorial(turn_duration, depth_duration, args.depth_distance,
                                        turn_direction=direction)[case]
                        cases.append((name, ref))
        else:
            cases.append((case, references[case]))
    for case, reference in cases:
        for seed in args.seeds:
            for index, spec in enumerate(args.controller):
                module, name = spec.split(":", 1)
                factory = getattr(importlib.import_module(module), name)
                trial = run_trial(
                    plant,
                    TrialCfg(duration_s=reference.duration_s, seed=seed,
                             sensors=SensorCfg(position_std_m=args.position_noise,
                                               position_delay_s=args.position_delay),
                             command_delay_s=args.command_delay,
                             computation_latency_s=args.computation_latency,
                             current_world_m_s=tuple(args.current),
                             pulses=tuple(Pulse(start, duration, (x, y, z))
                                          for start, duration, x, y, z in args.pulse)),
                    reference, factory(vehicle), controller_name=spec,
                )
                directory = args.output / case / str(seed) / str(index)
                save_trial(trial, directory)
                results.append({"case": case, "seed": seed, "controller": spec,
                                "metrics": evaluate(
                                    trial, args.horizontal_tolerance,
                                    args.vertical_tolerance, args.along_tolerance)})
                (args.output / "summary.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
