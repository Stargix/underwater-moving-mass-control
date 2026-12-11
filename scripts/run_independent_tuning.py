"""Symmetric development tuning and held-out paired rail-predictor comparison."""

import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from run_rail_predictor_study import PLANTS, references
from run_spatial_benchmark import main as run_benchmark

GRID = ("shared", "vertical_x2", "rail_half", "both")
PREDICTORS = ("zero", "calibrated")
HELD_OUT = tuple(range(17001, 17011))


def run(job):
    root, phase, predictor, case, horizon, plant, seed = job
    folder = Path(root) / phase / predictor / case / f"h{horizon}" / Path(plant).stem / str(seed)
    spec = f"rov_mjlab.controllers.independent_tuning:{predictor}__{case}__h{horizon}"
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
            str(folder),
        ],
        extra_references=references(),
    )
    return str(folder)


def read_job(job):
    root, phase, predictor, case, horizon, plant, seed = job
    folder = Path(root) / phase / predictor / case / f"h{horizon}" / Path(plant).stem / str(seed)
    records = json.loads((folder / "summary.json").read_text())
    if len(records) != 1:
        raise ValueError(f"Incomplete/ambiguous episode: {folder}")
    path = folder / "combined" / "plant_0" / str(seed) / "0"
    metadata = json.loads((path / "metadata.json").read_text())
    spatial = json.loads((path / "spatial_metrics.json").read_text())
    m = metadata["metrics"]
    return {
        "phase": phase,
        "predictor": predictor,
        "weight_case": case,
        "horizon": horizon,
        "plant": plant,
        "seed": seed,
        "completed": spatial["completed"],
        "failure": m["failure"],
        "peak_m": m["position_max_abs_z_m"] if spatial["completed"] else None,
        "rmse_m": m["position_rmse_z_m"] if spatial["completed"] else None,
        "motor_variation": spatial["motor_command_total_variation"],
        "motor_saturation": spatial["motor_saturation_fraction"],
        "corridor_success": spatial["confirmation_success"],
    }


def digest():
    paths = (
        sorted(Path("src").rglob("*.py"))
        + sorted(Path("configs").glob("*.yaml"))
        + sorted(Path("scripts").glob("*.py"))
    )
    h = hashlib.sha256()
    for path in paths:
        h.update(str(path).encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def execute(jobs, workers, ledger):
    errors = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run, j): j for j in jobs}
        for i, f in enumerate(as_completed(futures), 1):
            try:
                record = {"job": [str(x) for x in futures[f]], "status": "done", "path": f.result()}
            except Exception as exc:  # noqa: BLE001 -- preserve worker failures
                record = {
                    "job": [str(x) for x in futures[f]],
                    "status": "error",
                    "error": repr(exc),
                }
                errors.append(record)
            with ledger.open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            print(f"{i}/{len(jobs)} {record}", flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} failures; inspect {ledger}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--phase", choices=("development", "independent", "all"), default="all")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "source_sha256": digest(),
        "grid": GRID,
        "predictors": PREDICTORS,
        "plants": PLANTS,
        "development_seeds": [301, 302],
        "independent_seeds": HELD_OUT,
        "reference": "combined",
        "selection": "for each predictor choose one grid point minimizing mean whole-episode peak vertical error across both plants and development seeds; a failure disqualifies the setting; tie follows grid order",
        "held_out": "compare selected configurations at 2.0 s, plus shared weights at 2.0 s and 2.4 s, same seeds/plants; paired primary metric whole-episode peak vertical error",
        "limitations": "small grid and two development seeds; paired noise only, no physical validation; multiple secondary comparisons exploratory",
    }
    manifest = a.output / "protocol.json"
    canonical = json.loads(json.dumps(protocol))
    if manifest.exists() and json.loads(manifest.read_text()) != canonical:
        raise ValueError("Source or protocol changed; use a new output directory")
    if not manifest.exists():
        if any(a.output.iterdir()):
            raise ValueError("Output directory is not empty")
        manifest.write_text(json.dumps(protocol, indent=2) + "\n")
    dev = [
        (a.output, "development", pr, c, 10, plant, seed)
        for pr in PREDICTORS
        for c in GRID
        for plant in PLANTS
        for seed in (301, 302)
    ]
    selection_path = a.output / "selection.json"
    if a.phase in ("development", "all"):
        execute(dev, a.workers, a.output / "jobs.jsonl")
        records = [read_job(j) for j in dev]
        scores = {}
        for pr in PREDICTORS:
            for c in GRID:
                sub = [r for r in records if r["predictor"] == pr and r["weight_case"] == c]
                scores[f"{pr}/{c}"] = (
                    sum(r["peak_m"] for r in sub) / 4 if all(r["completed"] for r in sub) else None
                )
        selected = {}
        for pr in PREDICTORS:
            valid = [c for c in GRID if scores[f"{pr}/{c}"] is not None]
            if not valid:
                raise RuntimeError(f"No complete development setting for {pr}")
            selected[pr] = min(valid, key=lambda c: scores[f"{pr}/{c}"])
        selection = {
            "mean_peak_m": scores,
            "selected": selected,
            "source_sha256": protocol["source_sha256"],
        }
        if selection_path.exists() and json.loads(selection_path.read_text()) != selection:
            raise ValueError("Selection differs from frozen selection")
        selection_path.write_text(json.dumps(selection, indent=2) + "\n")
        print("Frozen development selection:", json.dumps(selection), flush=True)
    if a.phase in ("independent", "all"):
        selection = json.loads(selection_path.read_text())
        if selection["source_sha256"] != protocol["source_sha256"]:
            raise ValueError("Selection hash differs")
        variants = [
            (pr, case, h)
            for pr in PREDICTORS
            for case, h in dict.fromkeys(
                [(selection["selected"][pr], 10), ("shared", 10), ("shared", 12)]
            )
        ]
        jobs = [
            (a.output, "independent", pr, c, h, plant, seed)
            for pr, c, h in variants
            for plant in PLANTS
            for seed in HELD_OUT
        ]
        print(f"Independent campaign: {len(jobs)} episodes", flush=True)
        execute(jobs, a.workers, a.output / "jobs.jsonl")
        results = [read_job(j) for j in jobs]
        with (a.output / "independent_trials.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
            w.writeheader()
            w.writerows(results)
        print("Saved", a.output / "independent_trials.csv", flush=True)


if __name__ == "__main__":
    main()
