"""Evaluate the selected helix using the existing CUDA cruise MPC."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import run_cruise_speed_study as study
from run_cruise_confirmation import plant_config
from run_cruise_cuda import run

ARCHIVE = Path("outputs/helix-slope-rotations/helix_1_5_rot0.npz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not ARCHIVE.exists():
        raise FileNotFoundError("Generate references with scripts/plot_helix_slope_rotations.py first")
    study.reference_archive = lambda case: ARCHIVE
    geometry = study.PathGeometry("selected_helix")
    cfg = plant_config("nominal")
    # Candidate positions are relative to the starting depth of the physical model.
    from prepare_cruise_benchmark import init_cruise
    sim, _, _ = init_cruise(cfg, speed=.18)
    geometry.spline.c[-1, :, 2] += sim.position[2]
    geometry.nodes = geometry.spline(geometry.grid)
    geometry.segments = np.diff(geometry.nodes[:, :2], axis=0)
    geometry.squares = np.sum(geometry.segments**2, axis=1)
    distance = np.linspace(0, geometry.length, 81)
    ref = study.TimedPath(geometry, distance, np.full_like(distance, .18))
    spec = {"reference": str(ARCHIVE), "sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
            "seeds": list(range(501, 509)), "plants": ["nominal", "slow_rate"],
            "method": "existing CUDA MPC, no trim preview", "speed_m_s": .18,
            "planned_duration_s": ref.duration_s, "solver_iterations": 300}
    print(json.dumps(spec, indent=2), flush=True)
    if args.dry_run:
        return
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "manifest.json").write_text(json.dumps(spec, indent=2)+"\n")
    for plant in spec["plants"]:
        print(f"Running {plant}, 8 seeds", flush=True)
        run("prescribed_helix", "envelope_constant", spec["seeds"],
            args.output / plant, 300, plant=plant_config(plant), ordered=True, reference=ref)
    print(f"Results saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
