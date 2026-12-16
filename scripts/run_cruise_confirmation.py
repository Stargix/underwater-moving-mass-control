"""Run resumable, paired cruise confirmation cohorts or a development parity check."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from prepare_cruise_benchmark import vehicle
from report_cruise_speed_study import spatial_metrics
from run_cruise_speed_study import (
    PathGeometry, PlanningFailure, TimedPath, project_trace, reference_archive,
    run as cpu_trial, schedule,
)

METHODS = ("envelope_constant", "adaptive_speed", "adaptive_speed_trim")
PLANTS = ("nominal", "buoyancy_high", "vertical_drag_low", "slow_rate", "soft_servo")
ROUTES = ("s_dive", "prescribed_helix")
SMOOTHING = 60.


def plant_config(name):
    if name in ("nominal", "slow_rate", "soft_servo"):
        return vehicle(name)
    cfg = vehicle("nominal")
    if name == "buoyancy_high":
        return replace(cfg, volume=(cfg.mass + .10) / cfg.water_density)
    if name == "vertical_drag_low":
        return replace(cfg, drag_linear_v=(*cfg.drag_linear_v[:2], .8*cfg.drag_linear_v[2]),
                       drag_quadratic_v=(*cfg.drag_quadratic_v[:2], .8*cfg.drag_quadratic_v[2]))
    raise ValueError(name)


def cpu_job(case, method, seed, folder, plant, smoothing=SMOOTHING):
    try:
        return cpu_trial((case, method, seed, folder), plant=plant, smoothing=smoothing,
                         ordered=True)
    except (FloatingPointError, RuntimeError) as exc:
        return {"case": case, "method": method, "seed": seed,
                "simulation_failure": str(exc), "actual_finish_s": None}
    except ValueError as exc:
        if "submerged operating domain" not in str(exc):
            raise
        return {"case": case, "method": method, "seed": seed,
                "simulation_failure": str(exc), "actual_finish_s": None}


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    pending.replace(path)


def batch(args, output, case, model, method, seeds):
    name = f"{case}-{model}-{method}-{seeds[0]}"
    dest = output / name
    if (dest/"batch.json").exists():
        return json.loads((dest/"batch.json").read_text())
    work = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=output))
    folder = work/"trials"
    plant = plant_config(model)
    try:
        if args.backend == "cuda":
            from run_cruise_cuda import run
            run(case, method, seeds, folder, args.iterations, plant=plant,
                smoothing=args.smoothing, ordered=True)
            rows = json.loads((folder/"summary.json").read_text())["results"]
        else:
            folder.mkdir()
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                tasks = [pool.submit(cpu_job,case,method,seed,folder,plant,args.smoothing) for seed in seeds]
                rows = [task.result() for task in tasks]
    except PlanningFailure as exc:
        rows = [{"case":case,"method":method,"seed":seed,"planning_failure":str(exc),
                 "actual_finish_s":None} for seed in seeds]
    for row in rows:
        row["plant"] = model
        trace = folder/f"{case}-{method}-{row['seed']}"/"trace.npz"
        if trace.exists():
            row.update(spatial_metrics(trace))
            row["trace"] = str(Path(name)/trace.relative_to(work))
        if row.get("planning_failure"):
            row["status"] = "planning_failure"
        elif row.get("simulation_error") or row.get("simulation_failure"):
            row["status"] = "simulation_failure"
            row["actual_finish_s"] = None
        elif row["actual_finish_s"] is None:
            row["status"] = "tracking_failure"
        else:
            row["status"] = "complete"
    write_json(work/"batch.json",rows)
    work.rename(dest)
    return rows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(args, cases, plants, methods, seeds):
    import rov_mjlab
    source = Path(rov_mjlab.__file__).parent
    source_hash = hashlib.sha256()
    for path in sorted(source.rglob("*.py")):
        source_hash.update(str(path.relative_to(source)).encode())
        source_hash.update(path.read_bytes())
    files = tuple(Path("scripts")/name for name in (
        "run_cruise_confirmation.py", "prepare_cruise_benchmark.py", "run_cruise_speed_study.py",
        "report_cruise_speed_study.py", "run_cruise_cuda.py"))
    return {"mode": args.mode, "backend": args.backend, "smoothing": args.smoothing,
            "iterations": args.iterations, "batch_size": args.batch_size, "seeds":seeds,
            "cases":list(cases), "methods":list(methods),
            "actual_plant":json.loads(json.dumps({p:asdict(plant_config(p)) for p in plants})),
            "nominal_planner_and_mpc":json.loads(json.dumps(asdict(vehicle("nominal")))),
            "paths_sha256":{c:digest(reference_archive(c)) for c in cases},
            "tools_sha256":{str(p):digest(p) for p in files},
            "source_sha256":source_hash.hexdigest(),
            "environment":subprocess.check_output(["uv","pip","freeze"],text=True).splitlines()
                if args.record_env else None}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("parity","confirm"),required=True)
    p.add_argument("--backend",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed-start",type=int)
    p.add_argument("--seeds",type=int)
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--iterations",type=int,default=300)
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--smoothing",type=float,default=SMOOTHING)
    p.add_argument("--record-env",action="store_true")
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args()
    start=a.seed_start if a.seed_start is not None else (135 if a.mode=="parity" else 501)
    count=a.seeds if a.seeds is not None else (2 if a.mode=="parity" else 8)
    if start<0 or min(count,a.workers,a.iterations,a.batch_size)<1 or not np.isfinite(a.smoothing) or a.smoothing<0:
        p.error("Use nonnegative seed/smoothing and positive counts")
    cases,plants,methods= (("curved_near_stop",),("nominal","slow_rate"),
                           ("envelope_constant","adaptive_speed_trim")) if a.mode=="parity" else (ROUTES,PLANTS,METHODS)
    seeds=list(range(start,start+count))
    spec=manifest(a,cases,plants,methods,seeds)
    total=len(cases)*len(plants)*len(methods)*len(seeds)
    print(f"{a.mode} {a.backend}: {total} episodes, {len(cases)} routes, {len(plants)} plants",flush=True)
    if a.dry_run:
        print(json.dumps(spec,indent=2))
        return
    a.output.mkdir(exist_ok=True,parents=True)
    marker=a.output/"manifest.json"
    if marker.exists() and json.loads(marker.read_text())!=spec:
        p.error("Output manifest differs. Use a fresh output directory.")
    if not marker.exists() and any(a.output.iterdir()):
        p.error("Output has files but no manifest.")
    if not marker.exists():
        write_json(marker,spec)
    import fcntl
    with (a.output/".lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            p.error("Another process is using this output.")
        rows=[]
        for case in cases:
            for model in plants:
                for method in methods:
                    for i in range(0,len(seeds),a.batch_size):
                        rows.extend(batch(a,a.output,case,model,method,seeds[i:i+a.batch_size]))
                        print(f"{len(rows)}/{total} {case} {model} {method}",flush=True)
        write_json(a.output/"summary.json",rows)


if __name__=="__main__":
    main()
