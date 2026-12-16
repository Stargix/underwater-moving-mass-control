"""Draw the actuator layout and reference geometry used to introduce the paper."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle

from plot_benchmark_3d_atlas import draw_helix, helix_core, helix_handles
from plot_fixed_clock_paper import (
    DESCENTS, DEPTH_START, END, LABELS, OUTPUT, SEEDS, cohort, decorate, load_reference, plt, save,
)

PATH_COLORS = (".25", "#0072B2", "#D55E00", "#009E73")
PATH_STYLES = (":", "--", "-", "-.")


def vehicle_layout(output, vehicle):
    fig, (top, side) = plt.subplots(1, 2, figsize=(7.08, 2.75), layout="constrained")
    rx, ry, rz = vehicle["radii"]
    rail_min, rail_max = vehicle["rail_range"]
    mass_x, _, mass_z = vehicle["moving_dimensions"]
    for ax, radial in ((top, ry), (side, rz)):
        ax.add_patch(Ellipse((0, 0), 2*rx, 2*radial, facecolor="#F1F5F8",
                             edgecolor="#294354", lw=1.1))
        ax.plot([-rx, rx], [0, 0], color=".65", lw=.65, ls=":")
        ax.set(aspect="equal", xlim=(-.32, .36), ylim=(-.225, .245))
        ax.set_axis_off()

    top.set_title("(a) Plan view", fontweight="bold", loc="left", fontsize=9)
    for i, thruster in enumerate(vehicle["thrusters"]):
        x, y, _ = thruster["position"]
        top.add_patch(Rectangle((x-.039, y-.018), .078, .036,
                                facecolor="#9DBDD4", edgecolor="#294354", lw=.9))
        top.annotate("", xy=(x+.115, y), xytext=(x+.041, y),
                     arrowprops={"arrowstyle": "-|>", "color": "#0072B2", "lw": 1.4})
        top.text(x+.12, y, rf"$T_{i+1}$", color="#0072B2", va="center")
    top.annotate("Fixed thrusters", xy=(-.12, .14), xytext=(-.29, .219),
                 arrowprops={"arrowstyle": "-", "lw": .65, "color": ".35"}, va="center")
    top.text(-.29, -.205, "Common thrust → forward motion\nThrust difference → yaw", va="center")

    side.set_title("(b) Side view", fontweight="bold", loc="left", fontsize=9)
    side.plot([rail_min, rail_max], [0., 0.], lw=2., color="#D55E00")
    for x in (rail_min, rail_max):
        side.plot([x, x], [-.014, .014], lw=1., color="#D55E00")
    side.add_patch(Rectangle((-mass_x/2, -mass_z/2), mass_x, mass_z, facecolor="#D55E00",
                             edgecolor=".2", lw=.7))
    side.annotate("", xy=(rail_max, -.044), xytext=(rail_min, -.044),
                  arrowprops={"arrowstyle": "<->", "color": "#D55E00", "lw": 1.0})
    side.text(0, -.105, f"Carriage travel ±{1000*rail_max:g} mm", ha="center", color="#A63F00")
    side.annotate(f"Moving mass ({vehicle['moving_mass']:.2f} kg)", xy=(0, .015), xytext=(-.28, .165),
                  arrowprops={"arrowstyle": "-", "lw": .65, "color": ".35"}, va="center")
    pitch = FancyArrowPatch((.283, -.044), (.284, .083), connectionstyle="arc3,rad=.55",
                            arrowstyle="-|>", mutation_scale=10, color="#294354", lw=1.)
    side.add_patch(pitch)
    side.text(.272, .12, "Pitch", color="#294354", ha="center")
    side.text(-.29, -.205, "Longitudinal mass shift changes trim", va="center")
    save(fig, output, "intro1_vehicle_layout")


def fixed_clock_geometry(output, trials):
    fig = plt.figure(figsize=(7.08, 3.6), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=(1.02, 1.25))
    plan = fig.add_subplot(gs[:, 0])
    depth = fig.add_subplot(gs[0, 1])
    course = fig.add_subplot(gs[1, 1], sharex=depth)
    time = np.linspace(0., 64., 641)
    handles = []
    for case, label, color, style in zip(DESCENTS, LABELS, PATH_COLORS, PATH_STYLES, strict=True):
        ref = load_reference(trials[case, 20, SEEDS[0]][2]["reference"])
        p, _ = ref.preview(time)
        line, = plan.plot(p[:, 0], p[:, 1], style, label=label, color=color, lw=1.45)
        handles.append(line)
        plan.scatter(*p[-1, :2], s=20, marker="s", color=color, zorder=4)
        if case == "depth_only":
            depth.plot(time, 100*(p[0, 2]-p[:, 2]), color=".15", lw=1.5)
            plan.scatter(*p[0, :2], s=25, marker="o", color=".14", zorder=4)
        else:
            course.plot(time, np.rad2deg([ref._components(t)[3] for t in time]),
                        style, color=color, lw=1.4)
    decorate(plan, "(a) Reference tracks", "Y (m)")
    plan.set(xlabel="X (m)", aspect="equal", ylim=(-.4, 9.2))
    plan.grid(alpha=.18)
    for ax in (depth, course):
        ax.axvspan(DEPTH_START, END, color=".92", zorder=0)
        ax.set_xlim(0, 64)
    decorate(depth, "(b) Shared vertical reference", "Depth change (cm)")
    decorate(course, "(c) Timing of the 90° turn", "Course rate (°/s)")
    depth.tick_params(labelbottom=False)
    course.set_xlabel("Time from episode reset (s)")
    handles.extend(Line2D([], [], color=".18", ls="none", marker=m, ms=4, label=label)
                   for m, label in (("o", "Start"), ("s", "Finish")))
    fig.legend(handles=handles, loc="outside lower center", frameon=False, ncols=6, fontsize=8)
    save(fig, output, "intro2_fixed_clock_benchmark")


def spatial_routes(output):
    sources = (
        ("(a) S-dive", Path("outputs/cruise-preparation-v2/s_dive.npz")),
        ("(b) Prescribed helix", Path("outputs/cruise-helix-v1/prescribed_helix.npz")),
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.08, 3.55), layout="constrained",
                             subplot_kw={"projection": "3d"})
    fig.suptitle("Depth relative to the start (m), vertical scale ×4", fontsize=9)
    for ax, (title, path), color in zip(axes, sources, PATH_COLORS[1:3], strict=True):
        with np.load(path) as data:
            p, time = data["position_m"].copy(), data["time_s"]
        p = p-p[0]
        p[:, 2] *= -1
        if path.stem == "prescribed_helix":
            draw_helix(ax, time, p, helix_core(path))
        else:
            ax.plot(*p.T, color=color, lw=1.55)
            ax.view_init(elev=24, azim=-64)
        ax.scatter(*p[0], color=".20", marker="o", s=22, depthshade=False)
        ax.scatter(*p[-1], color=".20", marker="s", s=22, depthshade=False)
        ax.set(title=title, xlabel="X (m)", ylabel="Y (m)")
        margin = .04*np.ptp(p, axis=0)
        low, high = p.min(axis=0)-margin, p.max(axis=0)+margin
        ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(high[2], low[2]))
        ax.set_box_aspect((high-low)*[1., 1., 4.])
        ax.tick_params(labelsize=7)
        ax.locator_params(nbins=5)
    handles = [Line2D([], [], color=".18", ls="none", marker=m, label=label, ms=4)
               for m, label in (("o", "Start"), ("s", "Finish"))]
    handles.extend(helix_handles())
    fig.legend(handles=handles, loc="outside lower center", frameon=False, ncols=5, fontsize=8)
    save(fig, output, "supp_spatial_tracking_routes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "pdf.fonttype": 42})
    args.output.mkdir(parents=True, exist_ok=True)
    trials = cohort(args.runs)
    vehicle_layout(args.output, trials["depth_only", 20, SEEDS[0]][2]["vehicle"])
    fixed_clock_geometry(args.output, trials)
    spatial_routes(args.output)


if __name__ == "__main__":
    main()
