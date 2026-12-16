"""Check the provisional CPU plant and cascade at two integration steps."""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from rov_mjlab.controllers import CascadeController
from rov_mjlab.experiments import TrialCfg, run_trial, save_trial
from rov_mjlab.params import load_config
from rov_mjlab.references import MANEUVER_BENCHMARK_CASES, make_maneuver_benchmark
from rov_mjlab.sensors import SensorCfg

LIMITS = {
    "position_difference_m": 0.02,
    "attitude_difference_deg": 2.0,
    "rail_difference_m": 0.003,
    "rmse_difference_m": 0.01,
}


def git_value(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def check_case(config, case, output, tolerance):
    nominal = load_config(config)
    reference = make_maneuver_benchmark(case, tuple(nominal.initial_position))
    settings = TrialCfg(
        duration_s=reference.duration_s,
        seed=7,
        sensors=SensorCfg(position_std_m=0.005, position_delay_s=0.08),
        command_delay_s=0.04,
        computation_latency_s=0.02,
        tracking_tolerance_m=tolerance,
    )
    trials = []
    for label, timestep in (("nominal", nominal.timestep), ("half", nominal.timestep / 2)):
        trial = run_trial(
            replace(nominal, timestep=timestep),
            settings,
            reference,
            CascadeController(nominal),
            controller_name="cascade",
        )
        save_trial(trial, output / case / label)
        trials.append(trial)

    first, second = trials
    baseline, finer = (trial.metrics() for trial in trials)
    row = {"case": case, "nominal": baseline, "half": finer, "passed": False}
    time_a, time_b = (np.array([state["time_s"] for state in trial.states]) for trial in trials)
    if (
        baseline["status"] != "completed"
        or finer["status"] != "completed"
        or time_a.shape != time_b.shape
        or not np.allclose(time_a, time_b, atol=1e-8, rtol=0)
    ):
        return row

    a, b = (
        {
            key: np.array([state[key] for state in trial.states])
            for key in ("position_world_m", "quaternion_wxyz", "rail_position_m")
        }
        for trial in (first, second)
    )
    quat_dot = np.sum(a["quaternion_wxyz"] * b["quaternion_wxyz"], axis=1)
    differences = {
        "position_difference_m": float(
            np.max(np.linalg.norm(a["position_world_m"] - b["position_world_m"], axis=1))
        ),
        "attitude_difference_deg": float(
            np.degrees(2 * np.arccos(np.clip(np.min(np.abs(quat_dot)), 0, 1)))
        ),
        "rail_difference_m": float(np.max(np.abs(a["rail_position_m"] - b["rail_position_m"]))),
        "rmse_difference_m": abs(baseline["position_rmse_m"] - finer["position_rmse_m"]),
    }
    row.update(differences)
    row["passed"] = (
        all(differences[key] <= limit for key, limit in LIMITS.items())
        and baseline["tracking_success"] is True
        and finer["tracking_success"] is True
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/thibault_rov_provisional.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--tracking-tolerance", type=float, default=0.20)
    args = parser.parse_args()
    if args.workers < 1 or not np.isfinite(args.tracking_tolerance) or args.tracking_tolerance <= 0:
        parser.error("Use positive workers and finite positive tracking tolerance.")
    args.output.mkdir(parents=True, exist_ok=False)
    for case in MANEUVER_BENCHMARK_CASES:
        (args.output / case).mkdir()
    timestep = load_config(args.config).timestep
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        jobs = [
            executor.submit(check_case, args.config, case, args.output, args.tracking_tolerance)
            for case in MANEUVER_BENCHMARK_CASES
        ]
        rows = [job.result() for job in jobs]
    summary = {
        "commit": git_value("rev-parse", "HEAD"),
        "working_tree_status": git_value("status", "--porcelain"),
        "config": args.config,
        "timesteps_s": [timestep, timestep / 2],
        "difference_limits": LIMITS,
        "synthetic_tracking_tolerance_m": args.tracking_tolerance,
        "cases": rows,
        "passed": all(row["passed"] for row in rows),
    }
    (args.output / "precontrol.json").write_text(json.dumps(summary, indent=2) + "\n")
    for row in rows:
        print(
            row["case"],
            "PASS" if row["passed"] else "FAIL",
            {key: row.get(key) for key in LIMITS},
            flush=True,
        )
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
