"""Run isolated development or reserved rail-predictor trials."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import hashlib
import json
import os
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
    depths = ((24., 16., .25), (40., 16., -.25))
    turn = ((40., 8., base.turns[0][2]),)
    return {
        "reversal": replace(base, name="reversal", turns=(), depths=depths, duration_s=64),
        "turn_only": replace(base, name="turn_only", turns=turn, depths=(), duration_s=64),
        "combined": replace(base, name="combined", turns=turn, depths=depths, duration_s=64),
    }


def run_one(job):
    root, method, plant, case, seed = job
    folder = Path(root) / method / Path(plant).stem / case / str(seed)
    spec = CONTROLLERS[method]
    run_benchmark(["--cases", case, "--seeds", str(seed), "--controller", spec,
                   "--plant-config", plant, "--position-noise", ".005",
                   "--position-delay", ".08", "--velocity-filter-s", ".5",
                   "--command-delay", ".04", "--computation-latency", ".02",
                   "--resume", "--output", str(folder)], extra_references=references())
    return str(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("pilot", "reserved-a", "reserved-b"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.phase == "pilot":
        methods, seeds, cases = list(CONTROLLERS), (301, 302), tuple(references())
    elif args.phase == "reserved-a":
        methods, seeds, cases = ("zero", "generic", "calibrated"), range(401, 411), tuple(references())
    else:
        methods, seeds, cases = ("calibrated", "adaptive"), range(601, 611), ("combined",)
    files = sorted(Path("src").rglob("*.py")) + sorted(Path("configs").glob("*.yaml"))
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path).encode())
        digest.update(path.read_bytes())
    spec = {"phase": args.phase, "source_sha256": digest.hexdigest(), "methods": list(methods),
            "seeds": list(seeds), "cases": list(cases), "plants": list(PLANTS)}
    jobs = [(args.output, method, plant, case, seed) for method in methods for plant in PLANTS
            for case in cases for seed in seeds]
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
        manifest.write_text(json.dumps(spec, indent=2)+"\n")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, job) for job in jobs]
        for number, future in enumerate(as_completed(futures), 1):
            print(f"{number}/{len(jobs)} {future.result()}", flush=True)


if __name__ == "__main__":
    main()
