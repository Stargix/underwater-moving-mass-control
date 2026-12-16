"""Build paper figures from recorded trials (PNG and vector PDF)."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_spatial_trial import load_reference, load_rows

CONFIRM = Path("outputs/paper-option-1/index/confirmation/summary.json")
FIXED = Path("outputs/rail-fixed-clock")
BLUE, RED, GREEN, GOLD = "#0072B2", "#D55E00", "#009E73", "#AA6F00"
MPC = "offline_slew_mpc"

def read(path):
    return json.loads(path.read_text())

def slow(row):
    return "sensitivity_slew_only" in row["plant"]

def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=210, bbox_inches="tight")
    plt.close(fig)

def phase_peak(row):
    return 100 * row["metrics"]["phases"]["depth_1"]["vertical_peak_m"]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in read(CONFIRM) if r["controller"].endswith(":" + MPC)]
    colors = [BLUE, RED, GOLD, GREEN]
    choices = [(False, "aligned", "Nominal\nAligned"),
               (True, "aligned", "Slow rail\nAligned"),
               (True, "aligned", "Slow rail\nDepth only"),
               (True, "depth_first", "Slow rail\nDepth first")]
    keys = [f"{p}_turn8_depth16_dir1" + ("_depth_only" if i == 2 else "")
            for i, (_, p, _) in enumerate(choices)]
    groups = [sorted((r for r in rows if slow(r) == s and r["case"] == key),
                     key=lambda r: r["seed"])
              for (s, _, _), key in zip(choices, keys, strict=True)]
    assert all([r["seed"] for r in g] == list(range(41, 49)) for g in groups)
    fig, ax = plt.subplots(figsize=(7.3, 3.8), layout="constrained")
    for i, (g, color) in enumerate(zip(groups, colors, strict=True)):
        peak = [phase_peak(r) for r in g]
        passed = [r["metrics"]["tracking_success"] for r in g]
        xs = i + np.linspace(-.12, .12, len(g))
        for x, y, yes in zip(xs, peak, passed, strict=True):
            ax.scatter(x, y, marker="o" if yes else "x", color=color, zorder=3)
        ax.hlines(np.mean(peak), i-.23, i+.23, color=color, lw=2)
        ax.text(i, .97, f"{sum(passed)}/{len(g)} pass", ha="center",
                transform=ax.get_xaxis_transform(), fontsize=9, va="top")
    ax.axhline(5, color=".4", ls=":", label="Vertical corridor tolerance")
    ax.plot([], [], "ko", label="Episode passes")
    ax.plot([], [], "kx", label="Episode fails")
    ax.set(xticks=range(4), xticklabels=[c[2] for c in choices],
           ylabel="Peak vertical error during descent (cm)", ylim=(0, 8))
    ax.legend(loc="lower right", ncol=3, fontsize=8, frameon=False)
    save(fig, out, "01_depth_peak")

    fig, axes = plt.subplots(4, 1, figsize=(7.3, 7.2), sharex=True, layout="constrained")
    seed = 41
    for (is_slow, _, label), g, color in zip(choices, groups, colors, strict=True):
        r = next(r for r in g if r["seed"] == seed)
        folder = Path(r["shard"]) / r["case"] / f"plant_{int(is_slow)}" / str(seed) / "1"
        ref = load_reference(read(folder / "metadata.json")["reference"])
        start, duration, _ = ref.depths[0]
        states = load_rows(folder / "truth.jsonl")[::4]
        t = np.array([v["time_s"] for v in states])
        select = (t >= start-7) & (t <= start+22)
        t = t[select]
        selected = [v for v, use in zip(states, select, strict=True) if use]
        z = np.array([v["position_world_m"][2] for v in selected])
        ref_z = ref.preview(t)[0][:, 2]
        xs = t-start
        axes[0].plot(xs, 100*(ref_z-z), color=color, label=label.replace("\n", " / "))
        axes[1].plot(xs, [1000*v["rail_position_m"] for v in selected], color=color)
        axes[1].plot(xs, [1000*v["rail_reference_m"] for v in selected], color=color,
                     ls="--", alpha=.55)
        axes[2].plot(xs, [np.degrees(v["roll_pitch_yaw_rad"][1]) for v in selected], color=color)
        axes[3].plot(xs, [np.linalg.norm(v["linear_velocity_world_m_s"][:2]) for v in selected],
                     color=color)
    for ax, ylabel in zip(axes, ["Depth error (cm)", "Carriage (mm)", "Pitch (°)",
                                "Horizontal speed (m/s)"], strict=True):
        ax.axvspan(0, duration, color=".94", zorder=0)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=.16)
    for tol in (-5, 5):
        axes[0].axhline(tol, color=".5", ls=":")
    axes[0].legend(ncol=2, fontsize=8, frameon=False)
    axes[1].plot([], [], "--", color=".4", label="Applied rail reference")
    axes[1].legend(fontsize=8, frameon=False)
    axes[-1].set_xlabel(f"Time from descent onset (s) · confirmation seed {seed}")
    save(fig, out, "02_descent_traces")

    # Draw the exact registered references, at a common time origin.
    from run_fixed_clock import references
    refs = references()
    fig, axes = plt.subplots(3, 1, figsize=(7.3, 4.3), sharex=True, layout="constrained")
    times = np.linspace(0, 64, 641)
    for ax, phase in zip(axes, ("turn_first", "aligned", "depth_first"), strict=True):
        ref = refs["fixed_" + phase]
        demand = np.asarray([ref._components(t) for t in times])
        a = ax.plot(times, np.degrees(demand[:, 3]), color=BLUE, label="Course rate")
        right = ax.twinx()
        b = right.plot(times, 100*demand[:, 5], color=RED, ls="--", label="Descent rate")
        ax.axvspan(24, 40, color=".93")
        ax.set_ylabel("°/s", color=BLUE)
        right.set_ylabel("cm/s", color=RED)
        ax.set_ylim(0, 24)
        right.set_ylim(0, 3.4)
        ax.text(.02,.84,phase.replace("_"," ").capitalize(),transform=ax.transAxes, fontsize=9)
        if phase == "turn_first":
            ax.legend(a+b,[line.get_label() for line in a+b],loc="upper right",
                      fontsize=8, frameon=False)
    axes[-1].set(xlim=(0,64), xlabel="Time from episode reset (s)")
    save(fig, out, "00_fixed_clock_protocol")

    fixed_rows = [r for f in sorted(FIXED.glob("*/summary.json")) for r in read(f)]
    if not fixed_rows:
        return
    phase_names = ("turn_first", "aligned", "depth_first")
    table = {(slow(r), r["seed"], r["case"]): r for r in fixed_rows}
    if len(table) != len(fixed_rows):
        raise ValueError("Duplicate fixed-clock observations")
    combined = defaultdict(dict)
    for is_slow, seed, case in table:
        depth = table.get((is_slow, seed, "fixed_depth_only"))
        if depth is None or case not in {"fixed_" + p for p in phase_names}:
            continue
        r = table[is_slow, seed, case]
        turn = table.get((is_slow, seed, case + "_turn_only"))
        combined[is_slow, case.removeprefix("fixed_")][seed] = (
            phase_peak(r)-phase_peak(depth), phase_peak(r), phase_peak(depth),
            int(r["metrics"]["tracking_success"]), int(depth["metrics"]["tracking_success"]),
            int(turn["metrics"]["tracking_success"]) if turn is not None else None)
    if len(fixed_rows) != 56 or not all(len(combined[s,p]) == 4 for s in (False, True) for p in phase_names):
        print(f"Fixed clock still incomplete: {len(fixed_rows)}/56")
        return
    with (out / "fixed_clock_pairs.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["plant", "phase", "seed", "peak_delta_cm", "combined_peak_cm",
                         "depth_only_peak_cm", "combined_pass", "depth_only_pass", "turn_only_pass"])
        for (is_slow, phase), pairs in sorted(combined.items()):
            for seed, values in sorted(pairs.items()):
                writer.writerow(["slow" if is_slow else "nominal", phase, seed, *values])
    fig, ax = plt.subplots(figsize=(7.3, 3.5), layout="constrained")
    lines = [
        "# Fixed-clock tracking results",
        "",
        "Descent from 24 to 40 s. Positive differences indicate higher peak depth error "
        "when adding the turn. Each row uses four paired position-noise seeds.",
        "",
        "| Plant | Timing | Combined peak (cm) | Depth-only peak (cm) | Mean paired difference (cm) | Paired range (cm) | Combined / depth-only / turn-only passes (each out of four) |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for i, phase in enumerate(phase_names):
        for s, off, col in ((False,-.15,BLUE),(True,.15,RED)):
            rs = [v for _,v in sorted(combined[s,phase].items())]
            delta = [r[0] for r in rs]
            ax.scatter(i+off+np.linspace(-.045,.045,len(rs)), delta, color=col,
                       label=("Slow rail" if s else "Nominal") if i == 0 else None)
            ax.hlines(np.mean(delta), i+off-.08, i+off+.08, color=col, lw=2)
            mean_delta, peak, base_peak = np.mean([r[:3] for r in rs], axis=0)
            counts = [sum(r[j] for r in rs) for j in (3, 4, 5)]
            label = "Slow rail" if s else "Nominal"
            lines.append(
                f"| {label} | {phase.replace('_', ' ')} | {peak:.2f} | {base_peak:.2f} | "
                f"{mean_delta:+.2f} | {min(delta):+.2f} to {max(delta):+.2f} | "
                f"{counts[0]} / {counts[1]} / {counts[2]} |"
            )
    ax.axhline(0, color=".42", lw=.8)
    ax.set(xticks=range(3), xticklabels=["Turn first","Aligned","Depth first"],
           ylabel="Change in peak vertical error (cm)",
           xlabel="Relative timing with the descent held fixed")
    ax.legend(frameon=False)
    save(fig, out, "03_fixed_clock")
    (out / "FIXED_CLOCK_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
