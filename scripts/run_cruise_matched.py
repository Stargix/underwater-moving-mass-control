"""Audit the S reference and compare cruise profiles with matched boundaries."""

import argparse
import json
from pathlib import Path

from run_cruise_speed_study import (
    ACCEL_MAX, TRIM_RATE, TRIM_RESERVE, YAW_MAX, PathGeometry, TimedPath,
    course_rate_per_progress, reference_archive, schedule, trim_solution,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline

from run_cruise_confirmation import PLANTS, SMOOTHING, plant_config
from run_cruise_cuda import run
from rov_mjlab.controllers.mpc_predictor import ReducedPredictor

CASE = "s_dive"
METHODS = ("envelope_constant", "adaptive_speed")
SEEDS = tuple(range(501, 509))
EXIT_SPEED_TOLERANCE = .015


class SmoothS(PathGeometry):
    def __init__(self):
        super().__init__(CASE)
        with np.load(reference_archive(CASE)) as source:
            position = source["position_m"]
            velocity = source["velocity_m_s"]
        progress = self.spline.x
        horizontal = velocity[:, :2]
        tangent = velocity / np.linalg.norm(horizontal, axis=1)[:, None]
        course = np.unwrap(np.arctan2(horizontal[:, 1], horizontal[:, 0]))
        archived_rate = np.abs(np.gradient(course, progress))
        check = np.linspace(0., self.length, 16001)
        self.audit = {
            "old_81_nodes_rad_s_at_0185": float(.185 * course_rate_per_progress(
                self.spline, np.linspace(0., self.length, 81)).max()),
            "old_dense_rad_s_at_0185": float(.185 * course_rate_per_progress(self.spline, check).max()),
            "archived_dense_rad_s_at_0185": float(.185 * archived_rate.max()),
        }
        self.spline = CubicSpline(progress, position, bc_type=((1, tangent[0]), (1, tangent[-1])))
        self.audit["corrected_dense_rad_s_at_0230"] = float(
            .23 * course_rate_per_progress(self.spline, check).max())
        self.audit["max_archived_knot_position_delta_m"] = float(
            np.max(np.linalg.norm(self.spline(progress) - position, axis=1)))
        self.audit["max_archived_tangent_delta"] = float(
            np.max(np.linalg.norm(self.spline(progress, 1) - tangent, axis=1)))
        self.nodes = self.spline(self.grid)
        self.segments = np.diff(self.nodes[:, :2], axis=0)
        self.squares = np.sum(self.segments**2, axis=1)


def certify(reference, cfg):
    """Check the executed time law on a finer mesh than the planner uses."""
    time = np.linspace(0., reference.duration_s, 6401)
    progress = reference.clock(time)
    speed = reference.clock(time, 1)
    geometry = reference.geometry.spline
    course = course_rate_per_progress(geometry, progress) * speed
    slope = geometry(progress, 1)[:, 2]
    predictor = ReducedPredictor(cfg)
    trim, motor = np.asarray([trim_solution(predictor, u, dz*u)
                              for u, dz in zip(speed, slope)]).T
    ratios = {
        "course_rate": float(course.max() / YAW_MAX),
        "rail_travel": float(np.abs(trim).max() / (cfg.rail_range[1] - TRIM_RESERVE)),
        "rail_slew": float(np.abs(np.gradient(trim, time)).max() / TRIM_RATE),
        "motor": float(np.abs(motor).max() / .8),
        "acceleration": float(np.abs(reference.clock(time, 2)).max() / ACCEL_MAX),
    }
    if max(ratios.values()) > 1.:
        raise ValueError(f"Planned profile exceeds the dense nominal margins: {ratios}")
    return ratios


def score(trace, reference, simulation_error):
    """Measure the first endpoint plane crossing after 99% route coverage."""
    geometry = reference.geometry
    tangent = geometry.spline(geometry.length, 1)[:2]
    direction = tangent / np.linalg.norm(tangent)
    goal = geometry.spline(geometry.length)
    along = (trace["position_m"][:, :2] - goal[:2]) @ direction
    projected = trace["projected"]
    hits = np.flatnonzero((along >= 0) & (projected[:, 0] >= .99 * geometry.length))
    index = int(hits[0]) if hits.size else len(along) - 1
    cross = projected[:index+1, 1].max()
    vertical = np.abs(projected[:index+1, 2]).max()
    exit_speed = float(trace["velocity_m_s"][index, :2] @ direction) if hits.size else None
    target = float(reference.clock(reference.duration_s, 1) * np.linalg.norm(tangent))
    reached = bool(hits.size and cross <= .05 and vertical <= .04 and
                   abs(exit_speed - target) <= EXIT_SPEED_TOLERANCE)
    return {
        "crossing_s": float(trace["times_s"][index]) if hits.size else None,
        "exit_speed_m_s": exit_speed,
        "exit_target_m_s": target,
        "peak_cross_cm": float(cross*100),
        "peak_vertical_cm": float(vertical*100),
        "success": reached,
        "simulation_error": simulation_error,
    }


def plot(output, refs, results):
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.0), layout="constrained")
    colors = ("tab:blue", "tab:orange")
    for (method, reference), color, style in zip(refs.items(), colors, ("-", "--")):
        s = np.linspace(0., reference.geometry.length, 1601)
        speeds = np.interp(s, reference.clock(reference.ts), reference.clock(reference.ts, 1))
        rate = course_rate_per_progress(reference.geometry.spline, s)*speeds
        label = method.replace("_", " ")
        axes[0, 0].plot(s, speeds, style, color=color, label=label)
        axes[0, 1].plot(s, rate, style, color=color)
        trial = output / "nominal" / method / f"{CASE}-{method}-{SEEDS[0]}" / "trace.npz"
        with np.load(trial) as trace:
            row = next(r for r in results if (r["plant"], r["method"], r["seed"]) ==
                       ("nominal", method, SEEDS[0]))
            time = trace["times_s"]
            keep = time <= row["crossing_s"] if row["crossing_s"] is not None else slice(None)
            axes[1, 0].plot(time[keep], 100*trace["projected"][keep, 1], style, color=color)
            axes[1, 1].plot(time[keep], 100*trace["projected"][keep, 2], style, color=color)
    axes[0, 0].legend(loc="lower right", fontsize=8)
    axes[0, 0].set_ylim(.16, .24)
    for ax, bound in zip(axes.flat, (.23, YAW_MAX, 5., 4.)):
        ax.axhline(bound, color=".4", linewidth=.75, linestyle=":")
        ax.grid(alpha=.2)
    axes[1, 1].axhline(-4., color=".4", linewidth=.75, linestyle=":")
    for ax, x, y in zip(axes.flat, ("Progress (m)", "Progress (m)", "Time (s)", "Time (s)"),
                       ("Planned speed (m/s)", "Planned course rate (rad/s)",
                        "Lateral error (cm)", "Vertical error (cm)")):
        ax.set(xlabel=x, ylabel=y)
    fig.savefig(output / "matched_s.pdf")
    fig.savefig(output / "matched_s.png", dpi=180)
    plt.close(fig)


def plot_geometry_audit(output, geometry):
    old = PathGeometry(CASE).spline
    progress = np.linspace(0., geometry.length, 16001)
    with np.load(reference_archive(CASE)) as source:
        vx, vy = source["velocity_m_s"][:, :2].T
    archived = np.abs(np.gradient(np.unwrap(np.arctan2(vy, vx)), old.x))
    fig, ax = plt.subplots(figsize=(7.4, 3.1), layout="constrained")
    ax.plot(progress, .185*course_rate_per_progress(old, progress), color=".68",
            linewidth=.65, label="Original Hermite curve")
    ax.plot(old.x, .185*archived, color="black", linestyle=":", label="Archived velocity")
    ax.plot(progress, .185*course_rate_per_progress(geometry.spline, progress),
            color="tab:blue", linewidth=1, label="Corrected C² curve")
    ax.axhline(YAW_MAX, color="tab:red", linestyle="--", linewidth=.8, label="Planning limit")
    ax.set(xlabel="Progress (m)", ylabel="Course rate at 0.185 m/s (rad/s)")
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    ax.grid(alpha=.2)
    fig.savefig(output / "s_geometry_audit.pdf")
    fig.savefig(output / "s_geometry_audit.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    cfg = plant_config("nominal")
    geometry = SmoothS()
    s, constant, adaptive, _ = schedule(geometry, cfg, SMOOTHING,
                                         dense_course=True, match_boundary=True)
    refs = dict(zip(METHODS, (TimedPath(geometry, s, np.full_like(s, constant)),
                              TimedPath(geometry, s, adaptive))))
    details = {
        "geometry": geometry.audit,
        "exit_tolerance_m_s": EXIT_SPEED_TOLERANCE,
        "locked_boundary_speed_m_s": constant,
        "planned_speed_range_m_s": {m: [float(ref.clock(ref.ts, 1).min()),
                                       float(ref.clock(ref.ts, 1).max())] for m, ref in refs.items()},
        "planned_duration_s": {m: ref.duration_s for m, ref in refs.items()},
        "nominal_margin_fraction": {m: certify(ref, cfg) for m, ref in refs.items()},
    }
    print(json.dumps(details, indent=2), flush=True)
    rows = []
    for plant in PLANTS:
        for method, ref in refs.items():
            folder = output / plant / method
            print(f"{plant} / {method}", flush=True)
            if not folder.exists():
                run(CASE, method, SEEDS, folder, 300, plant=plant_config(plant),
                    ordered=True, reference=ref)
            batch = json.loads((folder / "summary.json").read_text())["results"]
            if [row["seed"] for row in batch] != list(SEEDS):
                raise ValueError(f"Unexpected seeds in {folder}")
            for row in batch:
                with np.load(folder / f"{CASE}-{method}-{row['seed']}" / "trace.npz") as trace:
                    np.testing.assert_allclose(trace["planned_time_s"], ref.ts, rtol=0, atol=1e-12)
                    rows.append(dict(plant=plant, method=method, seed=row["seed"],
                                     **score(trace, ref, row["simulation_error"])))
    details["results"] = rows
    (output / "results.json").write_text(json.dumps(details, indent=2, allow_nan=False)+"\n")
    plot(output, refs, rows)
    plot_geometry_audit(output, geometry)


if __name__ == "__main__":
    main()
