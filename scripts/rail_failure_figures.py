"""Rebuild trajectory and diagnostic figures from completed experiments only."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle
from matplotlib.ticker import MaxNLocator
from plot_spatial_trial import load_reference

ROOT = Path("outputs/rail-nocturna-acotada-v1")
OUT = Path("outputs/rail-paper-figures-v2")
INDEPENDENT = Path("outputs/rail-independent-tuning-v1/audit-phase-v1")
COLORS = {"zero": "#0072B2", "calibrated": "#D55E00", "generic": "#009E73"}
NAMES = {
    "descent": "Descent",
    "combined": "Descent + turn/ascent",
    "overlap_left": "Turn during descent",
    "progressive_spiral": "Progressive spiral",
}


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def trial_path(case, plant, method, seed):
    return (
        ROOT
        / "trials"
        / case
        / plant
        / method
        / "shared"
        / "h10"
        / str(seed)
        / case
        / "plant_0"
        / str(seed)
        / "0"
    )


def trace(case, plant, method, seed):
    path = trial_path(case, plant, method, seed)
    meta = json.loads((path / "metadata.json").read_text())
    with (path / "truth.jsonl").open() as f:
        states = [json.loads(x) for x in f]
    with (path / "actions.jsonl").open() as f:
        actions = [json.loads(x) for x in f]
    ref = load_reference(meta["reference"])
    t = np.array([x["time_s"] for x in states])
    z = np.array([x["position_world_m"][2] for x in states])
    target = ref.start[2] - np.array([ref._components(x)[4] for x in t])
    return {
        "t": t,
        "error_cm": 100 * (z - target),
        "rail_mm": 1000 * np.array([x["rail_position_m"] for x in states]),
        "reference_mm": 1000 * np.array([x["rail_reference_m"] for x in states]),
        "pitch_deg": np.rad2deg([x["roll_pitch_yaw_rad"][1] for x in states]),
        "rail_effort": np.array([x["rail_effort_n"] for x in states]),
        "rail_velocity": np.array([x["rail_velocity_m_s"] for x in states]),
        "motor": np.array([x["applied_motors"] for x in actions]),
        "ref": ref,
        "meta": meta,
    }


def choose_cases():
    records = read_csv(ROOT / "audit-phase-v1/corridor_trials.csv")
    choices = {}
    for case, field in (
        ("overlap_left", "active_corridor"),
        ("progressive_spiral", "final_corridor"),
    ):
        candidates = sorted(
            (
                r
                for r in records
                if r["case"] == case
                and "thibault_rov_provisional" in r["plant"]
                and r[field] == "True"
            ),
            key=lambda r: (int(r["seed"]), r["predictor"]),
        )
        if not candidates:
            raise ValueError(f"No qualifying trace for {case}")
        choices[case] = {
            "seed": int(candidates[0]["seed"]),
            "predictor": candidates[0]["predictor"],
        }
    return choices


def figure1():
    fig = plt.figure(figsize=(7.16, 8.4), layout="constrained")
    grid = fig.add_gridspec(4, 2, height_ratios=[0.7, 2, 2, 0.9])
    top = fig.add_subplot(grid[0, 0])
    side = fig.add_subplot(grid[0, 1])
    for ax in (top, side):
        ax.set_axis_off()
        ax.set_xlim(-0.45, 0.6)
        ax.set_ylim(-0.3, 0.3)
        ax.add_patch(Ellipse((0, 0), 0.65, 0.24, facecolor="#F1F5F8", edgecolor="#294354"))
    top.set_title("Plan view", fontsize=8)
    for y, label in ((0.14, "$F_L$"), (-0.14, "$F_R$")):
        top.add_patch(Rectangle((-0.25, y - 0.025), 0.10, 0.05, color="#9DBDD4", ec="#294354"))
        top.annotate(
            "", xy=(0.02, y), xytext=(-0.14, y), arrowprops={"arrowstyle": "->", "color": "#0072B2"}
        )
        top.text(0.04, y, label, va="center", fontsize=7)
    side.set_title("Side view", fontsize=8)
    side.plot([-0.13, 0.13], [0, 0], color="#D55E00", lw=2)
    side.add_patch(Rectangle((-0.025, -0.035), 0.05, 0.07, color="#D55E00"))
    side.annotate(
        "moving mass $s$",
        xy=(0, 0.03),
        xytext=(-0.36, 0.22),
        fontsize=7,
        arrowprops={"arrowstyle": "-", "lw": 0.6},
    )
    side.add_patch(
        FancyArrowPatch(
            (0.31, -0.05),
            (0.31, 0.09),
            connectionstyle="arc3,rad=.55",
            arrowstyle="->",
            mutation_scale=9,
            color="#294354",
        )
    )
    side.text(0.35, 0.10, "pitch", fontsize=7)
    profile_grid = grid[3, :].subgridspec(1, 4)
    for index, case in enumerate(NAMES):
        ax = fig.add_subplot(grid[1 + index // 2, index % 2], projection="3d")
        data = trace(case, "thibault_rov_provisional", "zero", 17001)
        ref = data["ref"]
        time = np.linspace(0, 64, 321)
        p, _ = ref.preview(time)
        p = p - p[0]
        p[:, 2] *= -1
        ax.plot(p[:, 0], p[:, 1], np.zeros(len(p)), color=".7", ls=":", lw=0.7)
        ax.plot(*p.T, color="#0072B2", lw=1.5)
        ax.scatter(*p[0], color="black", s=13, depthshade=False)
        ax.scatter(*p[-1], color="black", s=13, marker="s", depthshade=False)
        for mark in (24, 40, 56):
            pt = p[np.argmin(abs(time - mark))]
            ax.scatter(*pt, color="#D55E00", s=9, depthshade=False)
        span = np.maximum(np.ptp(p, axis=0), [1.5, 1.5, 0.25])
        ax.set_box_aspect(span * [1, 1, 8])
        ax.invert_zaxis()
        ax.view_init(elev=25, azim=-65)
        ax.set_xlabel("x (m)", labelpad=0)
        ax.set_ylabel("y (m)", labelpad=0)
        ax.set_zlabel("")
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(3))
        if case == "descent":
            ax.set_yticks([0])
            ax.set_ylabel("")
            ax.text2D(0.85, 0.16, "y (m)", transform=ax.transAxes, fontsize=7)
        ax.tick_params(labelsize=6, pad=0)
        ax.set_title(f"({chr(97 + index)}) {NAMES[case]}", fontsize=9)
        profile = fig.add_subplot(profile_grid[0, index])
        profile.plot(time, p[:, 2], color="#0072B2", lw=1)
        profile.invert_yaxis()
        profile.set_xlim(0, 64)
        profile.set_xticks([0, 24, 40, 64])
        profile.tick_params(labelsize=6)
        profile.set_xlabel("t (s)", fontsize=6)
        if index == 0:
            profile.set_ylabel("Depth change (m)", fontsize=6)
        profile.grid(alpha=0.2)
    fig.savefig(OUT / "fig1_vehicle_atlas.pdf")
    fig.savefig(OUT / "fig1_vehicle_atlas.png", dpi=180)
    plt.close(fig)


def figure2(choices):
    paired = read_csv(ROOT / "paired_by_phase.csv")
    fig = plt.figure(figsize=(7.16, 7.3), layout="constrained")
    grid = fig.add_gridspec(4, 2, height_ratios=[1.15, 1, 1, 1])
    for col, plant in enumerate(("thibault_rov_provisional", "charlie_sensitivity_servo_only")):
        ax = fig.add_subplot(grid[0, col])
        for i, case in enumerate(NAMES):
            for j, comparison in enumerate(
                ("shared_calibrated_minus_zero", "shared_generic_minus_zero")
            ):
                vals = [
                    float(r["delta_m"]) * 1000
                    for r in paired
                    if r["case"] == case and plant in r["plant"] and r["comparison"] == comparison
                ]
                x = i + (-0.13 if j == 0 else 0.13) + np.linspace(-0.035, 0.035, len(vals))
                ax.scatter(x, vals, s=9, color=("#D55E00", "#009E73")[j], alpha=0.7)
                ax.plot(
                    [i + (-0.2 if j == 0 else 0.06), i + (-0.06 if j == 0 else 0.2)],
                    [np.median(vals)] * 2,
                    color="black",
                    lw=1,
                )
        ax.axhline(0, color="black", lw=0.5)
        ax.set_xticks(range(4), ["Descent", "Combined", "Overlap", "Spiral"], rotation=20)
        ax.set_title(("Nominal", "Soft servo")[col])
        if col == 0:
            ax.legend(
                handles=[
                    Line2D(
                        [],
                        [],
                        color="#D55E00",
                        marker="o",
                        linestyle="none",
                        markersize=4,
                        label="Calibrated − zero",
                    ),
                    Line2D(
                        [],
                        [],
                        color="#009E73",
                        marker="o",
                        linestyle="none",
                        markersize=4,
                        label="Generic − zero",
                    ),
                ],
                loc="upper left",
                frameon=True,
                fontsize=6,
            )
        ax.set_ylabel("Other − zero peak (mm)")
        ax.grid(alpha=0.2)
    for col, case in enumerate(("overlap_left", "progressive_spiral")):
        for method, color in COLORS.items():
            d = trace(case, "thibault_rov_provisional", method, choices[case]["seed"])
            mask = (d["t"] >= 20) & (d["t"] <= 64)
            for row, key in enumerate(("rail_mm", "pitch_deg", "error_cm"), 1):
                if method == "zero":
                    ax = fig.add_subplot(grid[row, col])
                    setattr(fig, f"_trace_{row}_{col}", ax)
                else:
                    ax = getattr(fig, f"_trace_{row}_{col}")
                ax.plot(d["t"][mask], d[key][mask], lw=0.8, color=color, label=method)
                if row == 3:
                    ax.axhline(4, color=".4", ls=":", lw=0.6)
                    ax.axhline(-4, color=".4", ls=":", lw=0.6)
                ax.grid(alpha=0.2)
                if col == 0:
                    ax.set_ylabel(("Rail (mm)", "Pitch (deg)", "$e_z$ (cm)")[row - 1])
                if row == 3:
                    ax.set_xlabel("Time (s)")
                else:
                    ax.tick_params(labelbottom=False)
                if row == 1:
                    ax.set_title(f"{NAMES[case]}, seed {choices[case]['seed']}")
    fig.legend(
        handles=[Line2D([], [], color=c, label=m) for m, c in COLORS.items()],
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    fig.savefig(OUT / "fig2_paired_and_traces.pdf")
    fig.savefig(OUT / "fig2_paired_and_traces.png", dpi=180)
    plt.close(fig)


def figure3():
    rows = read_csv(INDEPENDENT / "paired_phases.csv")
    fig = plt.figure(figsize=(7.16, 5.9), layout="constrained")
    grid = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.75])
    axes = np.array([[fig.add_subplot(grid[i, j]) for j in range(3)] for i in range(2)])
    for ax in axes.flat:
        ax.set_ylim(-1.4, 3.8)
    for i, plant in enumerate(("thibault_rov_provisional", "charlie_sensitivity_servo_only")):
        for j, group in enumerate(("shared_h10", "selected_h10", "shared_h12")):
            ax = axes[i, j]
            for k, window in enumerate(("descent", "maneuver", "post24")):
                v = [
                    float(r["delta_peak_cm"]) * 10
                    for r in rows
                    if r["plant"] == plant and r["comparison"] == group and r["window"] == window
                ]
                ax.scatter(
                    k + np.linspace(-0.12, 0.12, len(v)),
                    v,
                    s=10,
                    color=("#0072B2", "#D55E00", "#009E73")[k],
                    alpha=0.75,
                )
                ax.plot([k - 0.16, k + 0.16], [np.mean(v)] * 2, color="black", lw=1)
            ax.axhline(0, color="black", lw=0.6, ls="--")
            ax.grid(alpha=0.2)
            ax.set_xticks(range(3), ["24–40", "24–56", "24–64"])
            if i == 0:
                ax.set_title(("Shared, 2 s", "Selected, 2 s", "Shared, 2.4 s")[j])
            if j == 0:
                ax.set_ylabel(("Nominal", "Soft servo")[i] + "\nCalibrated − zero (mm)")
    adaptive = Path(
        "outputs/rail-adaptive-recheck-v1/adaptive/charlie_sensitivity_servo_only/combined/301/combined/plant_0/301/0"
    )
    with (adaptive / "controller.jsonl").open() as f:
        log = [json.loads(x) for x in f]
    ax = fig.add_subplot(grid[2, :])
    tau = np.array([x["rail_tau_s"] for x in log])
    ax.plot(np.arange(len(tau)) * 0.02, tau, color="#CC79A7", lw=0.8)
    ax.axhline(1, color="black", ls=":", lw=0.7)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("$\\hat{\\tau}$ (s)")
    ax.set_title("Adaptive diagnostic: soft servo, development seed 301", fontsize=8)
    ax.grid(alpha=0.2)
    fig.savefig(OUT / "fig3_tuning_horizon.pdf")
    fig.savefig(OUT / "fig3_tuning_horizon.png", dpi=180)
    plt.close(fig)


def diagnostic(choices):
    records = []
    for case, choice in choices.items():
        seed = choice["seed"]
        predictor = choice["predictor"]
        d = trace(case, "thibault_rov_provisional", predictor, seed)
        t = d["t"]
        window = (t >= 16) & (t <= 56) if case == "overlap_left" else t > 56
        idx = np.flatnonzero(window)[np.argmax(np.abs(d["error_cm"][window]))]
        records.append(
            {
                "case": case,
                "plant": "nominal",
                "predictor": predictor,
                "seed": seed,
                "peak_time_s": float(t[idx]),
                "vertical_error_cm": float(d["error_cm"][idx]),
                "rail_position_mm": float(d["rail_mm"][idx]),
                "rail_velocity_mm_s": float(d["rail_velocity"][idx] * 1000),
                "pitch_deg": float(d["pitch_deg"][idx]),
                "rail_effort_n": float(d["rail_effort"][idx]),
                "rail_limit_mm": list(np.array(d["meta"]["vehicle"]["rail_range"]) * 1000),
                "selection": "lowest qualifying seed; not necessarily typical",
            }
        )
    (OUT / "trace_selection_and_values.json").write_text(json.dumps(records, indent=2) + "\n")
    for row in records:
        print(row, flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42})
    choices = choose_cases()
    diagnostic(choices)
    figure1()
    figure2(choices)
    figure3()
    print("Wrote figures to", OUT)


if __name__ == "__main__":
    main()
