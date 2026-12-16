"""Serial exploratory wall-clock deadline experiment on the existing pilot case."""

import argparse
import csv
import json
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from run_rail_predictor_study import references

from rov_mjlab.controllers.mpc import (
    offline_calibrated_mpc,
    offline_generic_rail_mpc,
    offline_slew_mpc,
)
from rov_mjlab.experiments import TrialCfg, run_trial, save_trial
from rov_mjlab.params import load_config
from rov_mjlab.sensors import SensorCfg
from rov_mjlab.spatial_metrics import evaluate

FACTORIES = {
    "zero": offline_slew_mpc,
    "generic": offline_generic_rail_mpc,
    "calibrated": offline_calibrated_mpc,
}
PLANTS = {
    "nominal": "configs/thibault_rov_provisional.yaml",
    "soft": "configs/charlie_sensitivity_servo_only.yaml",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=301)
    p.add_argument("--methods", nargs="+", choices=FACTORIES, default=list(FACTORIES))
    p.add_argument("--plants", nargs="+", choices=PLANTS, default=list(PLANTS))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "methods": args.methods,
        "plants": {k: PLANTS[k] for k in args.plants},
        "seed": args.seed,
        "case": "combined",
        "fixed_delay_s": 0.06,
        "deadline_s": 0.02,
        "fallback": "hold last accepted command",
        "solver_budget_s": 0.5,
        "control_hz": 50,
        "limitations": "Serial synchronous calls; late output is discarded at tick boundary; controller internal state still advances. Does not model overlapping jobs, multiple missed periods or scheduler/hardware timing. Wall-time varies with machine load. Both modes include the same fixed simulated 60 ms command latency.",
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2))
    nominal = load_config(PLANTS["nominal"])
    ref = references()["combined"]
    rows = []
    for plant_name in args.plants:
        path = PLANTS[plant_name]
        plant = load_config(path)
        for method in args.methods:
            factory = FACTORIES[method]
            for mode in ("fixed_latency", "deadline_hold"):
                print(f"{plant_name} {method} {mode}", flush=True)
                settings = TrialCfg(
                    duration_s=ref.duration_s,
                    seed=args.seed,
                    sensors=SensorCfg(
                        position_std_m=0.005, position_delay_s=0.08, velocity_filter_s=0.5
                    ),
                    command_delay_s=0.04,
                    computation_latency_s=0.02,
                    deadline_s=0.02 if mode == "deadline_hold" else None,
                )
                trial = run_trial(plant, settings, ref, factory(nominal), controller_name=method)
                folder = args.output / plant_name / method / mode
                save_trial(trial, folder)
                spatial = evaluate(trial, 0.1, 0.05, 0.1, 1.0)
                (folder / "spatial_metrics.json").write_text(json.dumps(spatial, indent=2))
                total = np.asarray(trial.computation_s)
                active = [x for x in trial.controller_log if "solver_s" in x]
                solver = np.array([x["solver_s"] for x in active])
                quadratic = np.array([x["quadratic_s"] for x in active])
                m = trial.metrics()
                rows.append(
                    {
                        "plant": plant_name,
                        "method": method,
                        "mode": mode,
                        "seed": args.seed,
                        "status": trial.status,
                        "ticks": len(total),
                        "deadline_late": int(np.sum(total > 0.02)),
                        "fallbacks": sum(a["deadline_missed"] for a in trial.actions),
                        "full_p95_ms": float(np.percentile(total, 95) * 1000),
                        "solver_p95_ms": float(np.percentile(solver, 95) * 1000),
                        "quadratic_p95_ms": float(np.percentile(quadratic, 95) * 1000),
                        "vertical_rmse_cm": m["position_rmse_z_m"] * 100,
                        "vertical_max_cm": m["position_max_abs_z_m"] * 100,
                        "position_rmse_cm": m["position_rmse_m"] * 100,
                    }
                )
                with (args.output / "summary.csv").open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=rows[0])
                    w.writeheader()
                    w.writerows(rows)
                print(json.dumps(rows[-1]), flush=True)


if __name__ == "__main__":
    main()
