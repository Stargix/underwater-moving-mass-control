"""Run independent maneuver-grid shards and collect their trial indexes."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def run_shard(output, turn, depth, isolated):
    name = f"turn{turn}_depth{depth}_{'isolated' if isolated else 'combined'}"
    directory = output / name
    cases = ["depth_first", "aligned", "turn_first"] if isolated else [
        "depth_first", "depth_leads", "aligned", "depth_lags", "turn_first"
    ]
    command = [
        sys.executable, "scripts/run_spatial_benchmark.py",
        "--controller", "rov_mjlab.controllers.cascade:cascade_full_rail_preview_30",
        "--controller", "rov_mjlab.controllers.mpc:offline_slew_mpc",
        "--controller", "rov_mjlab.controllers.mpc:offline_calibrated_mpc",
        "--cases", *cases, "--turn-durations", str(turn), "--depth-durations", str(depth),
        "--seeds", "7", "--output", str(directory),
    ]
    if isolated:
        command.append("--only-isolated")
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    result = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
    (output / f"{name}.log").write_text(result.stdout + result.stderr)
    return name, result.returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = [(turn, depth, isolated) for turn in (12, 8, 6) for depth in (24, 16, 12)
            for isolated in (False, True)]
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_shard, args.output, *job) for job in jobs]
        for future in as_completed(futures):
            name, code = future.result()
            print(f"{name}: exit {code}", flush=True)
            if code:
                failures.append(name)
    rows = []
    for directory in sorted(args.output.iterdir()):
        if not directory.is_dir() or not (directory / "summary.json").exists():
            continue
        for row in json.loads((directory / "summary.json").read_text()):
            row["shard"] = directory.name
            rows.append(row)
    (args.output / "summary.json").write_text(json.dumps(rows, indent=2))
    (args.output / "settings.json").write_text(json.dumps({
        "depth_distance": 0.25, "workers": args.workers, "shard_failures": failures,
        "note": "Concurrent host timing is diagnostic; remeasure timing serially.",
    }, indent=2))
    if failures:
        raise SystemExit(f"Failed shards: {', '.join(failures)}")


if __name__ == "__main__":
    main()
