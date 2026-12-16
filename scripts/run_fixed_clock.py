"""Run paired turn timing contrasts with a fixed depth reference."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

# Import NumPy and the simulator after limiting threads in each process.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

from run_spatial_benchmark import main as run_benchmark
from rov_mjlab.spatial_benchmark import factorial

SEEDS = (201, 202, 203, 204)
OUTPUT = Path("outputs/rail-fixed-clock")
DEPTH_START = 24
CONTROLLER = "rov_mjlab.controllers.mpc:offline_slew_mpc"

def references():
    base = factorial()["aligned"]
    depth = ((DEPTH_START, 16.0, 0.25),)
    result = {"depth_only": replace(base, name="depth_only", turns=(), depths=depth, duration_s=64)}
    for phase, turn_start in (("turn_first", 12), ("aligned", 28), ("depth_first", 44)):
        turn = ((turn_start, 8.0, base.turns[0][2]),)
        result[phase] = replace(result["depth_only"], name=phase, turns=turn)
        name = phase + "_turn_only"
        result[name] = replace(result[phase], name=name, depths=())
    # Prefixed names avoid the existing factorial dispatcher.
    return {"fixed_" + k: v for k, v in result.items()}

PLANTS = ("configs/thibault_rov_provisional.yaml", "configs/charlie_sensitivity_slew_only.yaml")

def run_case(job):
    seed, case, plant = job
    suffix = "slow" if "sensitivity" in plant else "nominal"
    run_benchmark([
        "--cases", case, "--seeds", str(seed), "--controller", CONTROLLER,
        "--plant-config", plant, "--position-noise", "0.005",
        "--position-delay", "0.08", "--velocity-filter-s", "0.5",
        "--command-delay", "0.04", "--computation-latency", "0.02", "--resume",
        "--output", str(OUTPUT / f"{seed}-{case}-{suffix}"),
    ], extra_references=references())
    return seed, case, suffix

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    expected_source = Path("outputs/paper-option-1/evaluation-source/src").resolve()
    import rov_mjlab
    if not Path(rov_mjlab.__file__).resolve().is_relative_to(expected_source):
        sys.exit(f"Run with PYTHONPATH={expected_source}")
    done = {(r["seed"], r["case"], r["plant"])
            for path in OUTPUT.glob("*/summary.json") for r in json.loads(path.read_text())}
    expected = [(seed, case, plant) for seed in SEEDS for case in references() for plant in PLANTS]
    jobs = [job for job in expected if job not in done]
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        tasks = [executor.submit(run_case, job) for job in jobs]
        for number, task in enumerate(as_completed(tasks), len(expected) - len(jobs) + 1):
            print(f"{number}/{len(expected)} {task.result()}", flush=True)
