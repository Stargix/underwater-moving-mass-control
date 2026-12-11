"""Generate exploratory IEEE-column figures and a table from saved results."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"zero": "#0072B2", "calibrated": "#D55E00", "generic": "#009E73"}
LABELS = {"zero": "Zero", "calibrated": "Calibrated", "generic": "Generic"}


def rows(path):
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 7,
            "axes.titlesize": 8,
            "axes.labelsize": 7,
            "legend.fontsize": 6,
            "pdf.fonttype": 42,
        }
    )
    trials = rows(ROOT / "outputs/rail-confirmation-v1/analysis/trials.csv")
    horizon = rows(ROOT / "outputs/rail-horizon-dev-v1/sensitivity.csv")
    weights = rows(ROOT / "outputs/rail-weight-sensitivity-dev-v2/paired_vs_zero.csv")
    fig, ax = plt.subplots(3, 1, figsize=(3.5, 4.2), layout="constrained")
    ax[0].set_xlim(0, 10)
    ax[0].set_ylim(-2, 2)
    ax[0].set_axis_off()
    hull = plt.Rectangle((1, -0.65), 8, 1.3, fill=False, lw=1.4)
    ax[0].add_patch(hull)
    ax[0].plot([3, 7], [0, 0], color="black", lw=1)
    ax[0].scatter([4.2], [0], s=65, marker="s", color="#D55E00")
    ax[0].annotate(
        "moving mass $s$", (4.2, 0.2), (3.2, 1.2), arrowprops={"arrowstyle": "->", "lw": 0.7}
    )
    ax[0].annotate(
        "$F_L, F_R$", (8.8, -0.5), (7.7, -1.4), arrowprops={"arrowstyle": "->", "lw": 0.7}
    )
    ax[0].set_title("(a) Vehicle concept (schematic)")
    ax[1].text(
        0.5,
        0.5,
        "Measurements  →  MPC + rail predictor  →  motors + rail",
        ha="center",
        va="center",
        fontsize=6,
        transform=ax[1].transAxes,
    )
    ax[1].text(
        0.5,
        0.13,
        "Zero: no lag   |   Generic: 0.25 s   |   Calibrated: 0.175 s",
        ha="center",
        transform=ax[1].transAxes,
        fontsize=6,
    )
    ax[1].set_axis_off()
    ax[1].set_title("(b) Common controller, three predictors")
    for i, (label, start, duration) in enumerate(
        [("Descent", 24, 16), ("Ascent", 40, 16), ("Turn", 40, 8)]
    ):
        ax[2].barh(i, duration, left=start, height=0.5, color=["#0072B2", "#56B4E9", "#D55E00"][i])
        ax[2].text(
            start + duration / 2, i, label, ha="center", va="center", fontsize=6, color="white"
        )
    ax[2].set_xlim(0, 64)
    ax[2].set_yticks([])
    ax[2].set_xlabel("Time (s)")
    ax[2].set_title("(c) Combined maneuver; descent-only omits turn and ascent")
    fig.savefig(a.output / "figure1.pdf")
    plt.close(fig)
    fig, ax = plt.subplots(2, 2, figsize=(3.5, 4.0), layout="constrained")
    for j, plant in enumerate(("thibault_rov_provisional", "charlie_sensitivity_servo_only")):
        for i, case in enumerate(("combined", "descent")):
            sub = [r for r in trials if plant in r["plant"] and r["case"] == case]
            for seed in sorted({r["seed"] for r in sub}):
                vals = [
                    next(
                        float(r["vertical_peak_m"]) * 100
                        for r in sub
                        if r["seed"] == seed and r["method"] == m
                    )
                    for m in ("zero", "calibrated", "generic")
                ]
                ax[i, j].plot([0, 1, 2], vals, color=".65", lw=0.5, alpha=0.7)
                ax[i, j].scatter(
                    [0, 1, 2],
                    vals,
                    c=[COLORS[m] for m in ("zero", "calibrated", "generic")],
                    s=7,
                    zorder=3,
                )
            ax[i, j].axhline(4, color="black", lw=0.6, ls=":")
            ax[i, j].set_xticks([0, 1, 2], ["Z", "C", "G"])
            ax[i, j].set_ylabel("Peak $|e_z|$ (cm)")
            ax[i, j].set_title(f"{case}, " + ("nominal" if j == 0 else "soft servo"))
            ax[i, j].grid(alpha=0.2)
    fig.savefig(a.output / "figure2.pdf")
    plt.close(fig)
    fig, ax = plt.subplots(4, 1, figsize=(3.5, 6.5), layout="constrained")
    for plant, ls in (("thibault_rov_provisional", "-"), ("charlie_sensitivity_servo_only", "--")):
        for method, color in COLORS.items():
            sub = sorted(
                (r for r in horizon if r["plant"] == plant and r["method"] == method),
                key=lambda r: int(r["horizon"]),
            )
            ax[0].plot(
                [int(r["horizon"]) * 0.2 for r in sub],
                [float(r["vertical_peak_cm"]) for r in sub],
                color=color,
                ls=ls,
                marker="o",
                ms=2,
                label=LABELS[method] if ls == "-" else None,
            )
    ax[0].set_xlabel("Horizon (s)")
    ax[0].set_ylabel("Peak $|e_z|$ (cm)")
    ax[0].set_title("(a) Horizon: development seed 301")
    ax[0].legend(ncol=3)
    ax[0].grid(alpha=0.2)
    cases = ["shared", "vertical_x2", "rail_effort_half", "vertical_x2_rail_effort_half"]
    for i, case in enumerate(cases):
        vals = [float(r["delta_peak_cm_vs_zero"]) * 10 for r in weights if r["weight_case"] == case]
        ax[1].scatter(
            np.full(len(vals), i) + np.linspace(-0.12, 0.12, len(vals)), vals, color="#D55E00", s=12
        )
    ax[1].axhline(0, color="black", lw=0.6)
    ax[1].set_xticks(range(4), ["Shared", "$Q_z$ ×2", "$R_s$ ×0.5", "Both"])
    ax[1].set_ylabel("Calibrated − zero (mm)")
    ax[1].set_title("(b) Weight sensitivity: development seeds 301–302")
    ax[1].grid(alpha=0.2)
    base = (
        ROOT
        / "outputs/rail-adaptive-recheck-v1/adaptive/charlie_sensitivity_servo_only/combined/301/combined/plant_0/301/0"
    )
    with (base / "controller.jsonl").open() as f:
        log = [json.loads(line) for line in f]
    tau = np.array([item["rail_tau_s"] for item in log])
    ax[2].plot(np.arange(len(tau)) * 0.02, tau, color="#CC79A7", lw=0.8)
    ax[2].axhline(1.0, color="black", lw=0.6, ls=":")
    ax[2].set_xlabel("Time (s)")
    ax[2].set_ylabel("$\\hat{\\tau}$ (s)")
    ax[2].set_title("(c) Adaptive fit: soft servo, development seed 301")
    ax[2].grid(alpha=0.2)
    for i, method in enumerate(("zero", "calibrated", "generic")):
        subset = [r for r in trials if r["method"] == method]
        vals = [float(r["controller_p95_s"]) * 1000 for r in subset]
        sol = [float(r["solver_p95_s"]) * 1000 for r in subset]
        ax[3].scatter(np.full(len(vals), i) - 0.12, vals, s=4, color=COLORS[method], alpha=0.5)
        ax[3].scatter(np.full(len(sol), i) + 0.12, sol, s=4, color="black", alpha=0.5)
    ax[3].axhline(20, color="black", lw=0.6, ls=":")
    ax[3].set_xticks(range(3), ["Z", "C", "G"])
    ax[3].set_ylabel("Per-run p95 (ms)")
    ax[3].set_title("(d) Controller (colour) and solver (black)")
    ax[3].grid(alpha=0.2)
    fig.savefig(a.output / "figure3.pdf")
    plt.close(fig)
    summary = []
    for plant in ("thibault_rov_provisional", "charlie_sensitivity_servo_only"):
        for case in ("combined", "descent"):
            for method in ("zero", "calibrated", "generic"):
                sub = [
                    r
                    for r in trials
                    if plant in r["plant"] and r["case"] == case and r["method"] == method
                ]
                summary.append(
                    {
                        "plant": plant,
                        "case": case,
                        "method": method,
                        "n": len(sub),
                        "mean_peak_cm": np.mean([float(r["vertical_peak_m"]) * 100 for r in sub]),
                        "mean_rmse_cm": np.mean([float(r["vertical_rmse_m"]) * 100 for r in sub]),
                        "completed": sum(r["completed"] == "True" for r in sub),
                        "corridor_pass": sum(r["corridor_all_time"] == "True" for r in sub),
                        "gates_passed": sum(int(r["gates_passed"]) for r in sub),
                        "gates_total": sum(int(r["gates_total"]) for r in sub),
                    }
                )
    with (a.output / "table1.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary[0], lineterminator="\n")
        w.writeheader()
        w.writerows(summary)
    print("Wrote figures and table to", a.output)


if __name__ == "__main__":
    main()
