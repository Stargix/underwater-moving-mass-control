"""Separate exploratory trajectory campaign, independent of frozen study outputs."""

import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from run_rail_predictor_study import PLANTS, references
from run_spatial_benchmark import main as run_benchmark

from rov_mjlab.spatial_benchmark import SpatialReference

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs/rail-nocturna-acotada-v1"


def trajectory_set():
    base = references()["descent"]
    data = {"descent": base, "combined": references()["combined"]}
    for sign, label in ((1, "left"),):
        name = f"overlap_{label}"
        data[name] = replace(base, name=name, turns=((28.0, 8.0, sign * np.pi / 2),))
        if sign < 0:
            continue
        name = "progressive_spiral"
        data[name] = SpatialReference(
            turns=(),
            depths=(),
            duration_s=64.0,
            name=name,
            cruise_rates=(
                (16.0, 4.0, 32.0, 0.09, 0.0035),
                (28.0, 4.0, 20.0, (2 * np.pi - 36 * 0.09) / 24, (0.25 - 36 * 0.0035) / 24),
            ),
        )
    return data


def variants(selection):
    return [
        ("zero", "shared", 10, "rov_mjlab.controllers.mpc:offline_slew_mpc"),
        ("calibrated", "shared", 10, "rov_mjlab.controllers.mpc:offline_calibrated_mpc"),
        ("generic", "shared", 10, "rov_mjlab.controllers.mpc:offline_generic_rail_mpc"),
    ]


def code_hash():
    h = hashlib.sha256()
    for path in (
        sorted((ROOT / "src").rglob("*.py"))
        + sorted((ROOT / "configs").glob("*.yaml"))
        + sorted((ROOT / "scripts").glob("*.py"))
    ):
        h.update(str(path.relative_to(ROOT)).encode())
        h.update(path.read_bytes())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()


def job_run(job):
    output, case, predictor, weight, horizon, spec, plant, seed = job
    folder = (
        Path(output)
        / "trials"
        / case
        / Path(plant).stem
        / predictor
        / weight
        / f"h{horizon}"
        / str(seed)
    )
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
        extra_references=trajectory_set(),
    )
    return str(folder)


def plot_preview(output):
    refs = trajectory_set()
    fig = plt.figure(figsize=(11, 8), layout="constrained")
    report = []
    for i, (name, ref) in enumerate(refs.items(), 1):
        t = np.linspace(0, ref.duration_s, 641)
        pos, vel = ref.preview(t)
        p = pos - pos[0]
        p[:, 2] *= -1
        ax = fig.add_subplot(2, 3, i, projection="3d")
        ax.plot(*p.T, lw=2, color="#0072B2")
        ax.plot(p[:, 0], p[:, 1], np.zeros(len(p)), color=".7", linestyle=":", linewidth=0.8)
        ax.scatter(*p[0], color="black", s=15)
        ax.scatter(*p[-1], color="black", marker="s", s=15)
        span = np.maximum(np.ptp(p, axis=0), [1.5, 1.5, 0.25])
        ax.set_box_aspect(span * [1, 1, 8])
        ax.invert_zaxis()
        ax.view_init(elev=25, azim=-65)
        ax.set_title(name)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_zlabel("depth (m)")
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(3))
        if name == "descent":
            ax.set_yticks([0.0])
        report.append(
            {
                "case": name,
                "duration_s": ref.duration_s,
                "depth_change_m": float(p[-1, 2]),
                "max_depth_m": float(p[:, 2].max()),
                "max_vertical_speed_m_s": float(np.abs(vel[:, 2]).max()),
                "overlap": ref.overlap(),
                "reference": asdict(ref),
            }
        )
    fig.suptitle("Candidate references — vertical display exaggerated ×8; not physical validation")
    fig.savefig(output / "candidate_trajectories.png", dpi=160)
    fig.savefig(output / "candidate_trajectories.pdf")
    plt.close(fig)
    (output / "reference_geometry.json").write_text(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--preview", action="store_true", help="Only draw references; no simulation")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Run two development-seed integration episodes in a separate output",
    )
    p.add_argument("--pilot", action="store_true", help="Run a smaller paired development pilot")
    a = p.parse_args()
    os.chdir(ROOT)
    selected = json.loads((ROOT / "outputs/rail-independent-tuning-v1/selection.json").read_text())
    ref = trajectory_set()
    var = variants(selected["selected"])
    seeds = list(range(17001, 17011))
    plants = PLANTS
    if a.smoke:
        if a.output == DEFAULT_OUTPUT:
            raise ValueError("Use a separate --output for the smoke run")
        ref = {k: ref[k] for k in ("overlap_left", "progressive_spiral")}
        var = var[:1]
        seeds = [301]
        plants = PLANTS[:1]
    if a.pilot:
        if a.output == DEFAULT_OUTPUT:
            raise ValueError("Use a separate --output for the pilot")
        var = [v for v in var if v[0] in ("zero", "calibrated") and v[1] == "shared" and v[2] == 10]
        seeds = [301, 302]
    jobs = [
        (a.output, c, pr, w, h, spec, plant, seed)
        for c in ref
        for pr, w, h, spec in var
        for plant in plants
        for seed in seeds
    ]
    print(
        f"{len(jobs)} episodes; {len(ref)} trajectories, {len(var)} variants, {len(plants)} plants, {len(seeds)} seeds",
        flush=True,
    )
    if a.preview:
        a.output.mkdir(parents=True, exist_ok=True)
        plot_preview(a.output)
        return
    protocol = {
        "purpose": "exploratory generalization; no claim of independent preregistered confirmation",
        "source_sha256": code_hash(),
        "selection": selected,
        "seeds": seeds,
        "plants": plants,
        "variants": var,
        "trajectories": {name: asdict(r) for name, r in ref.items()},
        "primary": "descriptive phase-specific and whole-episode tracking error on matched seeds; exploratory across new references",
        "secondary": [
            "vertical RMSE",
            "corridor from t=0",
            "gate outcomes",
            "motor variation",
            "rail limits",
            "simulation status",
        ],
        "limits": "unvalidated provisional vehicle; constant-speed reference with startup/stop ramps; no new observations of hardware; helix is newly defined, not the old 99-percent-terminated route",
    }
    canonical = json.loads(json.dumps(protocol))
    manifest = a.output / "manifest.json"
    a.output.mkdir(parents=True, exist_ok=True)
    if manifest.exists() and json.loads(manifest.read_text()) != canonical:
        raise ValueError("Source or protocol changed; choose a fresh output directory")
    if not manifest.exists():
        unexpected = [
            x.name
            for x in a.output.iterdir()
            if x.name
            not in (
                "candidate_trajectories.png",
                "candidate_trajectories.pdf",
                "reference_geometry.json",
            )
        ]
        if unexpected:
            raise ValueError(f"Existing files without manifest: {unexpected}")
        manifest.write_text(json.dumps(protocol, indent=2) + "\n")
    plot_preview(a.output)
    errors = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = {pool.submit(job_run, j): j for j in jobs}
        for index, future in enumerate(as_completed(futures), 1):
            job = futures[future]
            try:
                result = {"job": [str(x) for x in job], "status": "done", "path": future.result()}
            except Exception as exc:  # noqa: BLE001 -- retain every failed task
                result = {"job": [str(x) for x in job], "status": "error", "error": repr(exc)}
                errors.append(result)
            with (a.output / "jobs.jsonl").open("a") as f:
                f.write(json.dumps(result) + "\n")
            print(f"{index}/{len(jobs)} {result}", flush=True)
    rows = []
    for job in jobs:
        output, case, predictor, weight, horizon, _spec, plant, seed = job
        folder = (
            Path(output)
            / "trials"
            / case
            / Path(plant).stem
            / predictor
            / weight
            / f"h{horizon}"
            / str(seed)
        )
        path = folder / case / "plant_0" / str(seed) / "0"
        if not (path / "metadata.json").exists():
            continue
        meta = json.loads((path / "metadata.json").read_text())["metrics"]
        metrics = json.loads((path / "spatial_metrics.json").read_text())
        with (path / "truth.jsonl").open(encoding="utf-8") as stream:
            states = [json.loads(line) for line in stream]
        ref_case = ref[case]
        times = np.array([state["time_s"] for state in states])
        positions_z = np.array([state["position_world_m"][2] for state in states])
        target_z = ref_case.start[2] - np.array([ref_case._components(t)[4] for t in times])
        mask = times >= 24.0 - 1e-8
        phase_error = positions_z[mask] - target_z[mask]
        rows.append(
            {
                "case": case,
                "predictor": predictor,
                "weight": weight,
                "horizon": horizon,
                "plant": plant,
                "seed": seed,
                "completed": metrics["completed"],
                "failure": meta["failure"],
                "vertical_peak_m": meta["position_max_abs_z_m"] if metrics["completed"] else None,
                "startup_peak_m": metrics["phases"].get("acceleration", {}).get("vertical_peak_m"),
                "peak_from_24_s_m": float(np.max(np.abs(phase_error)))
                if len(phase_error)
                else None,
                "rmse_from_24_s_m": float(np.sqrt(np.mean(phase_error**2)))
                if len(phase_error)
                else None,
                "descent_phase_peak_m": metrics["phases"].get("depth_1", {}).get("vertical_peak_m"),
                "descent_phase_rmse_m": metrics["phases"].get("depth_1", {}).get("vertical_rmse_m"),
                "turn_phase_peak_m": metrics["phases"].get("turn_1", {}).get("vertical_peak_m"),
                "ascent_phase_peak_m": metrics["phases"].get("depth_2", {}).get("vertical_peak_m"),
                "spiral_phase_peak_m": metrics["phases"]
                .get("turn_cruise_1", {})
                .get("vertical_peak_m"),
                "vertical_rmse_m": meta["position_rmse_z_m"] if metrics["completed"] else None,
                "position_rmse_m": meta["position_rmse_m"] if metrics["completed"] else None,
                "position_peak_m": meta["position_max_error_m"] if metrics["completed"] else None,
                "corridor_success": metrics["confirmation_success"],
                "corridor_violation_fraction": metrics["corridor_violation_fraction_all_time"],
                "gates": len(metrics["gates"]),
                "gate_passes": sum(g["within_tolerance"] for g in metrics["gates"]),
                "motor_variation": metrics["motor_command_total_variation"],
                "motor_saturation_fraction": metrics["motor_saturation_fraction"],
                "rail_limit_fraction": metrics["rail_limit_fraction"],
            }
        )
    if rows:
        with (a.output / "trials.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    if errors:
        raise RuntimeError(f"{len(errors)} tasks failed; inspect jobs.jsonl")
    print(f"Complete: {len(rows)}/{len(jobs)} records: {a.output}", flush=True)


if __name__ == "__main__":
    main()
