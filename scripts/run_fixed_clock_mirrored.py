"""Run mirrored fixed-clock turn trials under the frozen evaluation source."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, "scripts")
from run_fixed_clock import CONTROLLER, PLANTS, SEEDS, references
from run_spatial_benchmark import main as benchmark

OUT = Path("outputs/rail-fixed-clock-mirrored-v1")


def job(task):
    seed, plant, case = task
    base = references()["fixed_" + case]
    turns = tuple((start, duration, -angle) for start, duration, angle in base.turns)
    name = "mirror_" + case
    ref = replace(base, name=name, turns=turns)
    suffix = "slow" if "sensitivity" in plant else "nominal"
    folder = OUT / f"{seed}-{case}-{suffix}"
    benchmark(["--cases", name, "--seeds", str(seed), "--controller", CONTROLLER,
               "--plant-config", plant, "--position-noise", "0.005",
               "--position-delay", "0.08", "--velocity-filter-s", "0.5",
               "--command-delay", "0.04", "--computation-latency", "0.02",
               "--resume", "--output", str(folder)], extra_references={name: ref})
    return str(folder)


if __name__ == "__main__":
    import rov_mjlab
    frozen = Path("outputs/paper-option-1/evaluation-source/src").resolve()
    if not Path(rov_mjlab.__file__).resolve().is_relative_to(frozen):
        sys.exit("Run with the frozen source in PYTHONPATH")
    tasks = [(seed, plant, case) for seed in SEEDS for plant in PLANTS
             for case in ("aligned", "aligned_turn_only")]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for number, future in enumerate(as_completed([pool.submit(job, task) for task in tasks]), 1):
            print(f"{number}/16 {future.result()}", flush=True)
