"""Render fixed-clock evidence from the archived paired trials."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

from plot_spatial_trial import load_reference, load_rows, plt
from run_fixed_clock import CONTROLLER, DEPTH_START, OUTPUT, PLANTS, SEEDS

DESCENTS = ("depth_only", "turn_first", "aligned", "depth_first")
CASES = DESCENTS + tuple(f"{c}_turn_only" for c in DESCENTS[1:])
LABELS = ("Descent only", "Turn first", "Aligned", "Turn after")
RATES = (20, 10)
COLORS = ("#0072B2", "#D55E00")
STYLES = ("-", "--")
END = DEPTH_START + 16


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cohort(root):
    trials = {}
    for summary in sorted(root.glob("*/summary.json")):
        for row in read(summary):
            case = row["case"].removeprefix("fixed_")
            seed = row["seed"]
            rate = RATES[PLANTS.index(row["plant"])]
            key = (case, rate, seed)
            if key in trials or not row["metrics"]["completed"] or row["controller"] != CONTROLLER:
                raise ValueError(f"Invalid or duplicate trial {key}")
            folders = (summary.parent / row["case"]).glob(f"plant_*/{seed}/*/metadata.json")
            trial, = [(p.parent, m) for p in folders if np.isclose(
                (m := read(p))["vehicle"]["rail_reference_slew_rate"]*1000, rate)]
            trials[key] = (row["metrics"], *trial)
    expected = {(case, rate, seed) for case in CASES for rate in RATES for seed in SEEDS}
    if trials.keys() != expected:
        raise ValueError(f"Missing {expected-trials.keys()}, extra {trials.keys()-expected}")
    for (case, rate, seed), (_, _, meta) in trials.items():
        nominal = trials[case, 20, SEEDS[0]][2]
        for key in ("reference", "controller", "controller_parameters", "source_sha256"):
            if meta[key] != nominal[key]:
                raise ValueError(f"Metadata differs for {(case, rate, seed)}: {key}")
        # Provenance is descriptive and labels the synthetic sensitivity case.
        vehicle = meta["vehicle"] | {"rail_reference_slew_rate": .02, "provenance": None}
        if vehicle != (nominal["vehicle"] | {"provenance": None}):
            raise ValueError(f"Unexpected plant change for {(case, rate, seed)}")
    return trials


def save(fig, output, name):
    for ext in ("pdf", "png"):
        fig.savefig(output / f"{name}.{ext}", dpi=260)
    plt.close(fig)


def decorate(ax, title, ylabel):
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=.22)
    ax.spines[["top", "right"]].set_visible(False)


def protocol(trials, output):
    fig, (depth_ax, turn_ax) = plt.subplots(2, sharex=True, figsize=(7.08, 3.28),
                                          layout="constrained")
    time = np.linspace(0, 64, 641)
    depth = load_reference(trials["depth_only", 20, SEEDS[0]][2]["reference"])
    depth_ax.plot(time, -100*depth.preview(time)[1][:, 2], color=".18", lw=1.5)
    for case, label, style in zip(DESCENTS[1:], LABELS[1:], (":", "-", "--"), strict=True):
        ref = load_reference(trials[case, 20, SEEDS[0]][2]["reference"])
        course = np.asarray([ref._components(t)[3] for t in time])
        turn_ax.plot(time, np.rad2deg(course), style, color=".22", label=label, lw=1.5)
    for ax in (depth_ax, turn_ax):
        ax.axvspan(DEPTH_START, END, color=".92", zorder=0)
        ax.set_xlim(0, 64)
    decorate(depth_ax, "(a) Common descent", "Descent rate (cm/s)")
    decorate(turn_ax, "(b) Turn schedule", "Course rate (°/s)")
    turn_ax.set(xlabel="Time from episode reset (s)", ylim=(-1, 29))
    turn_ax.legend(frameon=False, ncols=3, loc="upper center")
    save(fig, output, "fig1_fixed_clock_protocol")


def mechanism_trace(trial):
    metrics, folder, meta = trial
    truth = load_rows(folder / "truth.jsonl")
    actions = load_rows(folder / "actions.jsonl")
    time = np.asarray([row["time_s"] for row in truth])
    action_time = np.asarray([row["time_s"] for row in actions])
    ref = np.asarray([row["rail_reference_m"] for row in truth])
    after = np.asarray([row["rail_reference_after_step_m"] for row in actions])
    target = np.asarray([row["clipped_rail_target_m"] for row in actions])
    np.testing.assert_allclose(action_time, time[:-1], rtol=0., atol=1e-9)
    np.testing.assert_allclose(after, ref[1:], rtol=0., atol=1e-9)
    pos = np.asarray([row["position_world_m"] for row in truth])
    ref_pos, _ = load_reference(meta["reference"]).preview(time)
    error = 100*(ref_pos[:, 2] - pos[:, 2])
    keep = (time >= DEPTH_START) & (time <= END)
    np.testing.assert_allclose(np.abs(error[keep]).max(),
                               100*metrics["phases"]["depth_1"]["vertical_peak_m"], atol=1e-8)
    gap = np.abs(target-after)
    active = (action_time >= DEPTH_START) & (action_time < END)
    hits = time[(time >= DEPTH_START) & (time <= END) & (ref >= .0695)]
    signals = {"rail": 1000*np.asarray([r["rail_position_m"] for r in truth]),
               "ref": 1000*ref, "gap": 1000*np.r_[0., gap],
               "pitch": np.rad2deg([r["roll_pitch_yaw_rad"][1] for r in truth]), "error": error}
    diagnostics = {
        "limited_pct": 100*float(np.mean(gap[active] > 1e-8)),
        "peak_gap_mm": float(1000*gap[active].max()),
        "first_reference_at_69_5_mm_s": float(hits[0]) if hits.size else None,
        "onset_error_cm": float(np.interp(DEPTH_START, time, error)),
        "peak_time_s": float(time[np.flatnonzero(keep)[np.argmax(abs(error[keep]))]]),
    }
    return time, signals, diagnostics


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mechanism(trials, output):
    fig, axes = plt.subplots(4, 2, sharex=True, sharey="row", figsize=(7.08, 6.0),
                             layout="constrained")
    grid = np.linspace(18., 44., 1301)
    diagnostics = []
    for col, (case, title) in enumerate((("depth_only", "Descent only"), ("aligned", "Aligned turn"))):
        for rate, color, style in zip(RATES, COLORS, STYLES, strict=True):
            traces = [mechanism_trace(trials[case, rate, seed]) for seed in SEEDS]
            for (_, _, diag), seed in zip(traces, SEEDS, strict=True):
                diagnostics.append({"case": case, "rail_ref_limit_mm_s": rate, "seed": seed, **diag})
            data = {k: np.asarray([np.interp(grid, t, signals[k]) for t, signals, _ in traces])
                    for k in traces[0][1]}
            for ax, signal in zip(axes[:, col], ("rail", "gap", "pitch", "error"), strict=True):
                y = data[signal]
                ax.fill_between(grid, y.min(axis=0), y.max(axis=0), color=color, alpha=.14, lw=0)
                ax.plot(grid, y.mean(axis=0), style, color=color, lw=1.3)
            axes[0, col].plot(grid, data["ref"].mean(axis=0), ":", color=color, lw=1.1)
        titles = (title, "Reference lag", "Vehicle pitch", "Depth tracking")
        units = ("Carriage (mm)", "Target gap (mm)", "Pitch (°)", "Depth error (cm)")
        for row, ax in enumerate(axes[:, col]):
            ax.axvspan(DEPTH_START, END, color=".94", zorder=0)
            if case == "aligned":
                ax.axvspan(28, 36, color=".87", zorder=0)
            decorate(ax, f"({chr(97 + 2*row + col)}) {titles[row]}", units[row] if not col else "")
            ax.set_xlim(grid[0], grid[-1])
        axes[0, col].axhline(70, color=".5", ls="--", lw=.65)
        for boundary in (-5, 5):
            axes[3, col].axhline(boundary, color=".5", ls=":", lw=.8)
        axes[3, col].set_xlabel("Time from episode reset (s)")
    handles = [Line2D([], [], color=color, ls=style, label=f"{rate} mm/s slew limit")
               for rate, color, style in zip(RATES, COLORS, STYLES, strict=True)]
    handles.append(Line2D([], [], color=".3", ls=":", label="Servo reference"))
    fig.legend(handles=handles, frameon=False, loc="outside upper center", ncols=3)
    write_csv(output / "rail_mechanism_per_seed.csv", diagnostics)
    save(fig, output, "fig2_rail_mechanism")


def results(trials, output):
    rows, peak = [], {}
    for (case, rate, seed), (metrics, _, _) in sorted(trials.items()):
        cm = 100*metrics["phases"]["depth_1"]["vertical_peak_m"] if case in DESCENTS else None
        peak[case, rate, seed] = cm
        rows.append({"case": case, "rail_ref_limit_mm_s": rate, "seed": seed, "descent_peak_cm": cm,
                     "tracking_pass": int(metrics["tracking_success"]),
                     "motor_sat_fraction": metrics["motor_saturation_fraction"],
                     "yaw_margin_min_nm": metrics["minimum_yaw_margin_nm"]})
    write_csv(output / "fixed_clock_trials.csv", rows)

    def values(case, rate):
        return np.asarray([peak[case, rate, seed] for seed in SEEDS])

    def passes(case, rate):
        n = sum(trials[case, rate, seed][0]["tracking_success"] for seed in SEEDS)
        return f"{n}/{len(SEEDS)}"

    headings = ("Maneuver", "Peak at 20 (cm)", "Peak at 10 (cm)", "Paired change (cm)",
                "Pass at 20", "Pass at 10")
    cells = []
    for case, label in zip(DESCENTS, LABELS, strict=True):
        nominal, slow = (values(case, rate) for rate in RATES)
        d = slow-nominal
        cells.append((label, f"{nominal.mean():.2f}", f"{slow.mean():.2f}",
                      f"{d.mean():+.2f} [{d.min():+.2f}, {d.max():+.2f}]", passes(case, 20), passes(case, 10)))
    for case, label in zip(CASES[4:], LABELS[1:], strict=True):
        cells.append((f"Turn only ({label.lower()})", "—", "—", "—", passes(case, 20), passes(case, 10)))
    table = ["# Fixed-clock tracking results", "",
             "Rates in mm/s. Peak is mean of each trial’s maximum absolute depth error over 24–40 s. "
             "Paired change is 10 minus 20 mm/s, mean [min, max] over the same four position-noise seeds. "
             "Pass is the full-episode corridor and gate test.", "",
             "| " + " | ".join(headings) + " |", "|---|---:|---:|---:|---:|---:|"]
    table.extend("| " + " | ".join(row) + " |" for row in cells)
    (output / "table1_fixed_clock.md").write_text("\n".join(table)+"\n", encoding="utf-8")
    tex = [r"\begin{tabular}{lrrrrr}", r"\toprule", " & ".join(headings)+r" \\", r"\midrule"]
    tex.extend(" & ".join(row).replace("—", "--")+r" \\" for row in cells)
    tex.extend([r"\bottomrule", r"\end{tabular}"])
    (output / "table1_fixed_clock.tex").write_text("\n".join(tex)+"\n", encoding="utf-8")

    fig, (absolute, contrast) = plt.subplots(1, 2, figsize=(7.08, 3.15), layout="constrained")
    for i, case in enumerate(DESCENTS):
        for a, b, jitter in zip(values(case, 20), values(case, 10),
                                np.linspace(-.065, .065, len(SEEDS)), strict=True):
            absolute.plot([i-.21+jitter, i+.21+jitter], [a, b], color=".7", lw=.7, zorder=1)
            absolute.scatter(i-.21+jitter, a, color=COLORS[0], marker="o", s=14, zorder=2)
            absolute.scatter(i+.21+jitter, b, color=COLORS[1], marker="s", s=14, zorder=2)
    absolute.axhline(5, color=".42", ls=":", lw=.8)
    absolute.set(xticks=range(4), xticklabels=("Descent\nonly", "Turn\nfirst", "Aligned", "Turn\nafter"),
                 ylim=(0, 7.4))
    decorate(absolute, "(a) Peak depth error", "Peak |depth error| (cm)")
    for rate, color, marker in zip(RATES, COLORS, ("o", "s"), strict=True):
        offset = -.14 if rate == 20 else .14
        absolute.plot([], [], marker, color=color, ms=4, label=f"{rate} mm/s")
        for i, case in enumerate(DESCENTS[1:]):
            delta = values(case, rate)-values("depth_only", rate)
            x = i+offset+np.linspace(-.047, .047, len(SEEDS))
            contrast.scatter(x, delta, color=color, marker=marker, s=14, zorder=2)
            contrast.hlines(delta.mean(), i+offset-.079, i+offset+.079, color=color, lw=1.)
    d = values("depth_only", 10)-values("depth_only", 20)
    contrast.scatter(3+np.linspace(-.047, .047, len(SEEDS)), d, color=".2", marker="D", s=16)
    contrast.hlines(d.mean(), 2.91, 3.09, color=".2", lw=1.)
    contrast.axhline(0, color=".5", lw=.65)
    contrast.axvline(2.5, color=".6", lw=.5)
    contrast.set(xticks=range(4), xticklabels=("Turn\nfirst", "Aligned", "Turn\nafter", "Rate\nreduction"))
    decorate(contrast, "(b) Paired differences", "Change in peak error (cm)")
    absolute.legend(frameon=False, loc="lower left", ncols=2, fontsize=8)
    save(fig, output, "fig3_paired_tracking")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "pdf.fonttype": 42})
    trials = cohort(args.runs)
    args.output.mkdir(parents=True, exist_ok=True)
    protocol(trials, args.output)
    mechanism(trials, args.output)
    results(trials, args.output)


if __name__ == "__main__":
    main()
