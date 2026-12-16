"""Run the preselected rail-sensitivity confirmation with paired seeds."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def run_seed(output, seed, source):
    directory = output / f"seed_{seed}"
    command = [
        sys.executable, "scripts/run_spatial_benchmark.py",
        "--controller", "rov_mjlab.controllers.cascade_filtered:filtered_preview_60",
        "--controller", "rov_mjlab.controllers.mpc:offline_slew_mpc",
        "--controller", "rov_mjlab.controllers.mpc:offline_calibrated_mpc",
        "--cases", "depth_first", "aligned", "--include-isolated",
        "--turn-durations", "8", "--depth-durations", "16", "--seeds", str(seed),
        "--position-noise", "0.005", "--position-delay", "0.08", "--velocity-filter-s", "0.5",
        "--command-delay", "0.04", "--computation-latency", "0.02",
        "--plant-config", "configs/thibault_rov_provisional.yaml",
        "--plant-config", "configs/charlie_sensitivity_slew_only.yaml",
        "--output", str(directory),
    ]
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONPATH=str(source))
    result = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
    (output / f"seed_{seed}.log").write_text(result.stdout + result.stderr)
    return seed, result.returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1 or not args.source.is_dir():
        parser.error("workers must be positive and source must exist")
    args.output.mkdir(parents=True, exist_ok=False)
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_seed, args.output, seed, args.source) for seed in range(41, 49)]
        for future in as_completed(futures):
            seed, status = future.result()
            print(f"seed {seed}: exit {status}", flush=True)
            if status:
                failures.append(seed)
    rows = []
    for directory in sorted(args.output.glob("seed_*")):
        if directory.is_dir() and (directory / "summary.json").exists():
            for row in json.loads((directory / "summary.json").read_text()):
                row["shard"] = directory.name
                rows.append(row)
    (args.output / "summary.json").write_text(json.dumps(rows, indent=2))
    (args.output / "settings.json").write_text(json.dumps({
        "depth_distance": 0.25, "workers": args.workers, "shard_failures": failures,
        "source": str(args.source), "note": "Concurrent timing is diagnostic only.",
    }, indent=2))
    if failures:
        raise SystemExit(f"Failed seeds: {failures}")


if __name__ == "__main__":
    main()
