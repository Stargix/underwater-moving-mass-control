"""Plot every reference in the paper benchmark and in the original spatial suite."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from plot_fixed_clock_paper import CASES, DESCENTS, LABELS, OUTPUT, SEEDS, cohort, load_reference, plt, save
from rov_mjlab.spatial_benchmark import suite

SPATIAL_ARCHIVES = (
    ("S-dive · replay-derived", Path("outputs/cruise-preparation-v2/s_dive.npz")),
    ("Independently prescribed helix", Path("outputs/cruise-helix-v1/prescribed_helix.npz")),
)
LEGACY_LABELS = {
    "depth_first": "Descent first",
    "depth_leads": "Descent leads",
    "aligned": "Aligned turn and descent",
    "depth_lags": "Descent lags",
    "turn_first": "Turn first",
    "turn_left": "Left turn",
    "turn_right": "Right turn",
    "dive": "Straight dive",
    "ascent": "Straight ascent",
    "depth_reversal": "Depth reversal",
    "spatial_s": "Spatial S",
    "spatial_s_mirror": "Mirrored S",
    "spatial_s_variable_speed": "Spatial S · variable speed",
    "helical_inspection": "Original inspection helix",
}
DESCENT_BLUE = "#0072B2"
TURN_ONLY_TEAL = "#009E73"
CRUISE_ORANGE = "#B34C00"


def relative_depth(position):
    return (position-position[0]) * [1., 1., -1.]


def analytic_samples(reference):
    time = np.unique(np.r_[np.linspace(0., reference.duration_s, 401),
                           np.arange(10., reference.duration_s, 10.)])
    return time, relative_depth(reference.preview(time)[0])


def bounds(paths):
    p = np.vstack(paths)
    midpoint = (p.min(axis=0)+p.max(axis=0))/2
    half_span = .56*np.maximum(np.ptp(p, axis=0), [1.5, 1.5, .25])
    return midpoint-half_span, midpoint+half_span


def helix_core(archive):
    report = json.loads(archive.with_name("report.json").read_text(encoding="utf-8"))
    return tuple(report["core_s"])


HELIX_STYLES = (("Entry", "#535E67", "--"), ("Helical turn", CRUISE_ORANGE, "-"),
                ("Exit", "#535E67", "-."))


def helix_handles():
    return [Line2D([], [], color=color, ls=style, label=label)
            for label, color, style in HELIX_STYLES]


def draw_helix(ax, time, position, core):
    """Split the archived curve exactly at the two reported core times."""
    boundaries = (time[0], *core, time[-1])
    for (start, end), (_, color, style) in zip(zip(boundaries, boundaries[1:]), HELIX_STYLES,
                                               strict=True):
        knots = np.r_[start, time[(time > start) & (time < end)], end]
        ax.plot(*(np.interp(knots, time, axis) for axis in position.T),
                color=color, ls=style, lw=1.5)
    ax.view_init(elev=30, azim=-118)


def panel(ax, title, time, p, color, limits, core=None):
    low, high = limits
    ax.plot(p[:, 0], p[:, 1], np.zeros(len(p)), color=".70", ls=":", lw=.8)
    if core is None:
        ax.plot(*p.T, color=color, lw=1.6)
        ax.view_init(elev=25, azim=-65)
    else:
        draw_helix(ax, time, p, core)
    marks = np.arange(10., time[-1], 10.)
    if marks.size:
        knots = [np.interp(marks, time, p[:, j]) for j in range(3)]
        ax.scatter(*knots, color=color, edgecolors="white", linewidths=.45, s=15, depthshade=False)
    ax.scatter(*p[0], color=".14", marker="o", s=21, depthshade=False)
    ax.scatter(*p[-1], color=".14", marker="s", s=21, depthshade=False)
    ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(high[2], low[2]),
           xlabel="X (m)", ylabel="Y (m)")
    ax.set_box_aspect((high-low)*[1., 1., 8.], zoom=.92)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(3))
        axis.labelpad = 1.5
    if np.ptp(p[:, 1]) < 1e-9:
        ax.set_yticks([float(p[0, 1])])
    ax.tick_params(labelsize=7, pad=0)
    ax.set_title(title, fontsize=9.25, fontweight="bold", pad=2)


def atlas(output, name, items, rows, columns, heading):
    fig, axes = plt.subplots(rows, columns, figsize=(3.03*columns, 2.55*rows+.44),
                             subplot_kw={"projection": "3d"}, layout="constrained")
    fig.get_layout_engine().set(w_pad=.13)
    fig.suptitle(heading+"\nAll coordinates in metres · depth relative to start, vertical scale ×8",
                 fontsize=10.5, linespacing=1.5)
    for i, (ax, (title, *data)) in enumerate(zip(axes.flat, items)):
        panel(ax, f"({chr(97+i)}) {title}", *data)
    for ax in list(axes.flat)[len(items):]:
        ax.set_axis_off()
    handles = [
        Line2D([], [], color=".14", ls="none", marker="o", ms=4, label="Start"),
        Line2D([], [], color=".14", ls="none", marker="s", ms=4, label="Finish"),
        Line2D([], [], color=".45", ls="none", marker="o", ms=3, label="Every 10 s"),
        Line2D([], [], color=".65", ls=":", label="Horizontal projection at starting depth"),
    ]
    if any(len(item) == 6 for item in items):
        handles.extend(helix_handles())
    fig.legend(handles=handles, loc="outside lower center", ncols=4, fontsize=8, frameon=False)
    save(fig, output, name)


def paper_atlas(output, trials):
    labels = (*LABELS, "Turn only · early", "Turn only · aligned", "Turn only · late")
    target = [analytic_samples(load_reference(trials[case, 20, SEEDS[0]][2]["reference"]))
              for case in CASES]
    common_limits = bounds([p for _, p in target])
    items = [(label, t, p, DESCENT_BLUE if case in DESCENTS else TURN_ONLY_TEAL, common_limits)
             for label, (t, p), case in zip(labels, target, CASES, strict=True)]
    for label, path in SPATIAL_ARCHIVES:
        with np.load(path) as data:
            t, p = data["time_s"], relative_depth(data["position_m"])
        item = (label, t, p, CRUISE_ORANGE, bounds([p]))
        items.append((*item, helix_core(path)) if path.stem == "prescribed_helix" else item)
    atlas(output, "paper_benchmark_3d_atlas", items, 3, 3,
          "Fixed-clock benchmark (a–g) and separate cruise references (h–i)")


def legacy_atlas(output):
    archived = [(name, *analytic_samples(reference)) for name, reference in suite().items()]
    factorial_limits = bounds([p for _, _, p in archived[:5]])
    s_limits = bounds([p for name, _, p in archived if name.startswith("spatial_s")])
    items = []
    for i, (name, t, p) in enumerate(archived):
        if i < 5:
            color, limits = DESCENT_BLUE, factorial_limits
        elif name.startswith("spatial_s"):
            color, limits = "#6F4C9B", s_limits
        else:
            color, limits = TURN_ONLY_TEAL, bounds([p])
        items.append((LEGACY_LABELS[name], t, p, color, limits))
    atlas(output, "original_benchmark_3d_atlas", items, 4, 4, "Original spatial benchmark")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42})
    args.output.mkdir(parents=True, exist_ok=True)
    paper_atlas(args.output, cohort(args.runs))
    legacy_atlas(args.output)


if __name__ == "__main__":
    main()
