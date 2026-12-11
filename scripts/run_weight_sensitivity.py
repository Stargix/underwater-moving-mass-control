"""Development-only calibrated MPC weight sensitivity; never uses reserved seeds."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from run_rail_predictor_study import PLANTS, references
from run_spatial_benchmark import main as run_benchmark

CASES = ("shared", "vertical_x2", "rail_effort_half", "vertical_x2_rail_effort_half")
FACTORIES = {
    "shared": "calibrated_shared_weights",
    "vertical_x2": "calibrated_vertical_x2",
    "rail_effort_half": "calibrated_rail_effort_half",
    "vertical_x2_rail_effort_half": "calibrated_vertical_x2_rail_effort_half",
}


def run(job):
    root, weight_case, plant, seed = job
    output = Path(root) / weight_case / Path(plant).stem / str(seed)
    spec = f"rov_mjlab.controllers.weight_sensitivity:{FACTORIES[weight_case]}"
    run_benchmark(
        [
            "--cases",
            "combined",
            "--seeds",
            str(seed),
            "--controller",
            spec,
            "--plant-config",
            plant,
            "--position-noise",
            ".005",
            "--position-delay",
            ".08",
            "--velocity-filter-s",
            ".5",
            "--command-delay",
            ".04",
            "--computation-latency",
            ".02",
            "--horizontal-tolerance",
            ".05",
            "--vertical-tolerance",
            ".04",
            "--resume",
            "--output",
            str(output),
        ],
        extra_references=references(),
    )
    return str(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "cases": list(CASES),
        "plants": list(PLANTS),
        "seeds": [301, 302],
        "predictor": "calibrated tau=0.1751145493 s",
        "horizon": 10,
        "prediction_dt_s": 0.2,
        "iterations": 60,
        "solver_budget_s": 0.5,
        "maneuver": "combined",
        "position_noise_std_m": 0.005,
        "position_delay_s": 0.08,
        "command_delay_s": 0.04,
        "simulated_computation_latency_s": 0.02,
        "weights": {
            "shared": "original weights",
            "vertical_x2": "double stage_weights[2], vertical-position residual",
            "rail_effort_half": "halve action_weights[2::3], carriage action effort",
            "vertical_x2_rail_effort_half": "both changes",
        },
        "purpose": "exploratory development sensitivity; compare to paired zero baseline on identical seeds",
        "selection_warning": "Do not call the best grid point an independently optimized controller; grid is intentionally small.",
        "never_use_reserved_seeds": True,
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2))
    jobs = [(args.output, c, p, s) for c in CASES for p in PLANTS for s in (301, 302)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run, j): j for j in jobs}
        for i, f in enumerate(as_completed(futures), 1):
            print(f"{i}/{len(jobs)} {f.result()}", flush=True)
    rows = []
    for c in CASES:
        for plant in PLANTS:
            for seed in (301, 302):
                base = args.output / c / Path(plant).stem / str(seed)
                folder = next((base / "combined").glob("plant_*/*/*"))
                metadata = json.loads((folder / "metadata.json").read_text())
                spatial = json.loads((folder / "spatial_metrics.json").read_text())
                metrics = metadata["metrics"]
                rows.append(
                    {
                        "weight_case": c,
                        "plant": plant,
                        "seed": seed,
                        "completed": spatial["completed"],
                        "confirmation_success": spatial["confirmation_success"],
                        "vertical_peak_cm": 100 * metrics["position_max_abs_z_m"],
                        "vertical_rmse_cm": 100 * metrics["position_rmse_z_m"],
                        "controller_p95_ms": 1000 * spatial["controller_p95_s"],
                        "solver_p95_ms": 1000 * spatial["solver_timing_s"]["solver_s"]["p95"],
                        "failure": metrics["failure"],
                    }
                )
    with (args.output / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    baseline = Path("outputs/rail-predictor-pilot")
    pairs = []
    for r in rows:
        plant = Path(r["plant"]).stem
        seed = str(r["seed"])
        zero = (
            baseline
            / "zero"
            / plant
            / "combined"
            / seed
            / "combined"
            / "plant_0"
            / seed
            / "0"
            / "metadata.json"
        )
        zm = json.loads(zero.read_text())["metrics"]
        pairs.append(
            {
                **r,
                "zero_vertical_peak_cm": 100 * zm["position_max_abs_z_m"],
                "delta_peak_cm_vs_zero": r["vertical_peak_cm"] - 100 * zm["position_max_abs_z_m"],
            }
        )
    with (args.output / "paired_vs_zero.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pairs[0])
        w.writeheader()
        w.writerows(pairs)
    for c in CASES:
        vals = [r["delta_peak_cm_vs_zero"] for r in pairs if r["weight_case"] == c]
        print(
            c,
            "mean delta vs zero cm",
            sum(vals) / len(vals),
            "range",
            min(vals),
            max(vals),
            flush=True,
        )


if __name__ == "__main__":
    main()
