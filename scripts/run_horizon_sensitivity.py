"""Development-only shared horizon perturbation, paired with the existing pilot."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from run_rail_predictor_study import PLANTS, references
from run_spatial_benchmark import main as run_benchmark


def run(job):
    root, method, horizon, plant = job
    output = Path(root) / method / f"h{horizon}" / Path(plant).stem
    spec = f"rov_mjlab.controllers.rail_horizon_sensitivity:{method}_h{horizon}"
    run_benchmark(
        [
            "--cases",
            "combined",
            "--seeds",
            "301",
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    spec = {
        "seed": 301,
        "cases": ["combined"],
        "plants": PLANTS,
        "horizons": [8, 12],
        "methods": ["zero", "generic", "calibrated"],
        "prediction_dt": 0.2,
        "note": "Exploratory; compare nominal h10 using existing paired development pilot.",
    }
    (a.output / "protocol.json").write_text(json.dumps(spec, indent=2))
    jobs = [(a.output, m, h, p) for m in spec["methods"] for h in spec["horizons"] for p in PLANTS]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(run, j) for j in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            print(f"{i}/{len(jobs)} {future.result()}", flush=True)


if __name__ == "__main__":
    main()
