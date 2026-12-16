"""Run the three follow-up studies without modifying earlier results."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT = ROOT / "outputs/paper-option-1/evaluation-source/src"
SLOW = "configs/charlie_sensitivity_slew_only.yaml"
NOMINAL = "configs/thibault_rov_provisional.yaml"
MPC = "rov_mjlab.controllers.mpc:offline_slew_mpc"
CASCADE = "rov_mjlab.controllers.cascade_filtered:filtered_preview_60"
PHASES = ["depth_first", "depth_leads", "aligned", "depth_lags", "turn_first"]


def digest(path):
    h = hashlib.sha256()
    files = sorted(path.rglob("*.py")) if path.is_dir() else [path]
    for file in files:
        h.update(str(file.relative_to(path) if path.is_dir() else file.name).encode())
        h.update(file.read_bytes())
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/rail-followup-v1")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(101, 109)))
    parser.add_argument("--turn-duration", type=float, default=8.0)
    parser.add_argument("--depth-duration", type=float, default=16.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.turn_duration, args.depth_duration) <= 0:
        parser.error("Seeds must be unique and durations positive")
    os.chdir(ROOT)
    output = Path(args.output).resolve()
    runner = ROOT / "scripts/run_spatial_benchmark.py"
    if not SNAPSHOT.is_dir():
        parser.error(f"Missing frozen evaluation source: {SNAPSHOT}")
    common = [sys.executable, str(runner), "--plant-config", SLOW,
              "--position-noise", "0.005", "--position-delay", "0.08",
              "--velocity-filter-s", "0.5", "--command-delay", "0.04",
              "--computation-latency", "0.02", "--seeds", *map(str, args.seeds), "--resume"]
    phase = ["--cases", *PHASES, "--include-isolated", "--turn-durations",
             str(args.turn_duration), "--depth-durations", str(args.depth_duration)]
    studies = [
        ("phase_nominal_model", ["--config", NOMINAL, "--controller", MPC, "--controller", CASCADE, *phase]),
        ("phase_matched_model", ["--config", SLOW, "--controller", MPC, *phase]),
        ("same_path_timing", ["--config", NOMINAL, "--controller", MPC, "--controller", CASCADE,
                              "--cases", "spatial_s", "spatial_s_variable_speed"]),
    ]
    manifest = {
        "source_sha256": digest(SNAPSHOT), "runner_sha256": digest(runner),
        "nominal_config_sha256": digest(ROOT / NOMINAL), "slow_config_sha256": digest(ROOT / SLOW),
        "seeds": args.seeds, "turn_duration": args.turn_duration, "depth_duration": args.depth_duration,
        "note": "Existing frozen implementation; no new model calibration. Slow plant for every trial.",
    }
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        parser.error("Output already has a different manifest; choose a new --output directory")
    if output.exists() and not manifest_path.exists() and any(output.iterdir()):
        parser.error("Output is not empty and has no manifest; choose a new --output directory")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SNAPSHOT)
    if not args.dry_run:
        output.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    for name, options in studies:
        cmd = common + options + ["--output", str(output / name)]
        print(f"\n{name}: {shlex.join(cmd)}", flush=True)
        if not args.dry_run:
            process = subprocess.Popen(cmd, cwd=ROOT, env=env)
            expected = {"phase_nominal_model": 30, "phase_matched_model": 15,
                        "same_path_timing": 4}[name] * len(args.seeds)
            summary = output / name / "summary.json"
            try:
                while process.poll() is None:
                    count = len(json.loads(summary.read_text())) if summary.exists() else 0
                    print(f"{name}: {count}/{expected} trials", flush=True)
                    time.sleep(10)
                if process.returncode:
                    raise subprocess.CalledProcessError(process.returncode, cmd)
                print(f"{name}: complete", flush=True)
            except KeyboardInterrupt:
                process.terminate()
                process.wait()
                raise
    print("\nAnalyze with:", shlex.join([sys.executable, str(ROOT / "scripts/analyze_rail_followup.py"), str(output)]))


if __name__ == "__main__":
    main()
