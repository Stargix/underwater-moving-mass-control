"""Run isolated development or reserved rail-predictor trials."""

import argparse
import hashlib
import json
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

from run_spatial_benchmark import main as run_benchmark

from rov_mjlab.spatial_benchmark import factorial

CONTROLLERS = {
    "zero": "rov_mjlab.controllers.mpc:offline_slew_mpc",
    "generic": "rov_mjlab.controllers.mpc:offline_generic_rail_mpc",
    "calibrated": "rov_mjlab.controllers.mpc:offline_calibrated_mpc",
    "adaptive": "rov_mjlab.controllers.adaptive_rail:offline_adaptive_rail_mpc",
}
PLANTS = ("configs/thibault_rov_provisional.yaml", "configs/charlie_sensitivity_servo_only.yaml")


def references():
    base = factorial()["aligned"]
    depths = ((24.0, 16.0, 0.25), (40.0, 16.0, -0.25))
    turn = ((40.0, 8.0, base.turns[0][2]),)
    return {
        "descent": replace(base, name="descent", turns=(), depths=(depths[0],), duration_s=64),
        "reversal": replace(base, name="reversal", turns=(), depths=depths, duration_s=64),
        "turn_only": replace(base, name="turn_only", turns=turn, depths=(), duration_s=64),
        "combined": replace(base, name="combined", turns=turn, depths=depths, duration_s=64),
    }


def run_one(job):
    root, method, plant, case, seed = job
    folder = Path(root) / method / Path(plant).stem / case / str(seed)
    spec = CONTROLLERS[method]
    run_benchmark(
        [
            "--cases",
            case,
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
            str(folder),
        ],
        extra_references=references(),
    )
    metadata = json.loads(
        (folder / case / "plant_0" / str(seed) / "0" / "metadata.json").read_text()
    )
    return {
        "directory": str(folder),
        "simulation_status": metadata["metrics"]["status"],
        "failure": metadata["metrics"]["failure"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("pilot", "reserved-a", "reserved-b"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--freeze", action="store_true", help="Write the manifest only; do not run seeds"
    )
    args = parser.parse_args()
    if args.phase == "pilot":
        methods, seeds, cases = list(CONTROLLERS), (301, 302), ("reversal", "turn_only", "combined")
    elif args.phase == "reserved-a":
        methods, seeds, cases = (
            ("zero", "generic", "calibrated"),
            range(401, 411),
            ("combined", "descent"),
        )
    else:
        methods, seeds, cases = ("calibrated", "adaptive"), range(601, 611), ("combined",)
    files = (
        sorted(Path("src").rglob("*.py"))
        + sorted(Path("configs").glob("*.yaml"))
        + sorted(Path("scripts").glob("*.py"))
    )
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path).encode())
        digest.update(path.read_bytes())
    spec = {
        "phase": args.phase,
        "source_sha256": digest.hexdigest(),
        "methods": list(methods),
        "seeds": list(seeds),
        "cases": list(cases),
        "plants": list(PLANTS),
    }
    spec["protocol"] = {
        "hypothesis": "Compare paired tracking of zero, generic and calibrated rail predictors; no superiority is assumed.",
        "primary_metric": "max absolute vertical error during the complete 64 s trajectory, including failures as failures",
        "secondary_metrics": [
            "vertical RMSE",
            "full-episode lateral and vertical corridor",
            "phase gates",
            "solver time",
            "failure status",
        ],
        "corridor_m": {"lateral": 0.05, "vertical": 0.04},
        "gate_time_window_s": 1.0,
        "gate_crossing": "forward crossing in the scheduled +/- 1 s window",
        "actuation_delay_s": 0.04,
        "simulated_computation_latency_s": 0.02,
        "position_noise_std_m": 0.005,
        "position_delay_s": 0.08,
        "velocity_filter_s": 0.5,
        "adaptation": "excluded from confirmatory primary comparison; reserved-b remains a separate diagnostic",
        "estimand": "within-plant and case paired seed differences; report all 10 pairs and failures",
    }
    jobs = [
        (args.output, method, plant, case, seed)
        for method in methods
        for plant in PLANTS
        for case in cases
        for seed in seeds
    ]
    print(json.dumps(spec, indent=2), flush=True)
    print(f"{len(jobs)} episodes", flush=True)
    if args.dry_run:
        return
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        raise ValueError("Manifest differs; choose a fresh output directory")
    if not manifest.exists():
        if any(args.output.iterdir()):
            raise ValueError("Output is not empty")
        manifest.write_text(json.dumps(spec, indent=2) + "\n")
    if args.freeze:
        print(f"Manifest frozen at {manifest}; no episodes run", flush=True)
        return
    errors = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, job): job for job in jobs}
        for number, future in enumerate(as_completed(futures), 1):
            job = futures[future]
            try:
                outcome = {
                    "job": [str(x) for x in job],
                    "status": "completed",
                    "output": future.result(),
                }
            except Exception as exc:  # noqa: BLE001 - record every worker failure before raising
                outcome = {
                    "job": [str(x) for x in job],
                    "status": "error",
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                }
                errors.append(outcome)
            with (args.output / "job_outcomes.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(outcome) + "\n")
            print(f"{number}/{len(jobs)} {outcome}", flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} campaign jobs failed; inspect job_outcomes.jsonl")


if __name__ == "__main__":
    main()
