"""Compare batched GPU and independent CPU rollouts with identical actions."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from rov_mjlab.params import load_config
from rov_mjlab.scenarios import Command
from rov_mjlab.sim.cpu_backend import CpuROV
from rov_mjlab.sim.mjlab_backend import MjWarpROV


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.worlds < 1 or args.steps < 1:
        parser.error("worlds and steps must be positive")
    cfg = load_config("configs/thibault_rov_provisional.yaml")
    rng = np.random.default_rng(20261207)
    commands = rng.uniform([-0.3, -0.3, -0.04], [0.3, 0.3, 0.04],
                           size=(args.steps, args.worlds, 3)).astype(np.float32)
    cpu = [CpuROV(cfg) for _ in range(args.worlds)]
    start = perf_counter()
    for step in commands:
        for sim, action in zip(cpu, step, strict=True):
            sim.step(Command(*action))
    cpu_seconds = perf_counter() - start
    start = perf_counter()
    gpu = MjWarpROV(cfg, num_envs=args.worlds)
    init_seconds = perf_counter() - start
    # Warm-up compilation occurs on a separate instance and is reported separately.
    start = perf_counter()
    gpu.step_actions(commands[0])
    warmup_seconds = perf_counter() - start
    gpu.reset()
    start = perf_counter()
    for step in commands:
        gpu.step_actions(step)
    gpu_seconds = perf_counter() - start
    errors = []
    for index, sim in enumerate(cpu):
        actual, expected = gpu.state(index), sim.state()
        errors.append({
            "position_m": float(np.linalg.norm(actual["position_world_m"] - expected["position_world_m"])),
            "rail_m": float(abs(actual["rail_position_m"] - expected["rail_position_m"])),
        })
    report = {"worlds": args.worlds, "steps": args.steps, "cpu_seconds": cpu_seconds,
              "gpu_seconds": gpu_seconds, "gpu_init_seconds": init_seconds,
              "gpu_warmup_seconds": warmup_seconds, "errors": errors,
              "note": "Open-loop physics only; excludes closed-loop controllers and logging."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
