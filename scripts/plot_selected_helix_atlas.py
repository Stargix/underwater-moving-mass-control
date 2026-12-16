"""Render the paper atlas with the selected candidate helix."""
from pathlib import Path
import numpy as np
from plot_fixed_clock_paper import CASES, DESCENTS, LABELS, OUTPUT, SEEDS, cohort, load_reference, plt
import plot_benchmark_3d_atlas as atlas_plot
from plot_benchmark_3d_atlas import (
    CRUISE_ORANGE, DESCENT_BLUE, TURN_ONLY_TEAL, analytic_samples, atlas, bounds,
    relative_depth,
)

OUT = Path("outputs/helix-selected-atlas")
CANDIDATE = Path("outputs/helix-slope-rotations/helix_1_5_rot0.npz")
S_DIVE = Path("outputs/cruise-preparation-v2/s_dive.npz")


def main():
    plt.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42})
    OUT.mkdir(parents=True, exist_ok=True)
    trials = cohort(OUTPUT)
    labels = (*LABELS, "Turn only - early", "Turn only - aligned", "Turn only - late")
    targets = [analytic_samples(load_reference(trials[case, 20, SEEDS[0]][2]["reference"]))
               for case in CASES]
    common = bounds([p for _, p in targets])
    items = [(label, t, p, DESCENT_BLUE if case in DESCENTS else TURN_ONLY_TEAL, common)
             for label, (t, p), case in zip(labels, targets, CASES, strict=True)]
    with np.load(S_DIVE) as data:
        time = data["time_s"]
        position = relative_depth(data["position_m"])
    items.append(("S-dive - replay-derived", time, position, CRUISE_ORANGE, bounds([position])))
    with np.load(CANDIDATE) as data:
        time = data["time_s"]
        position = relative_depth(data["position_m"])
        core = tuple(data["core_s"])
    items.append(("Selected helix 1.5", time, position, CRUISE_ORANGE, bounds([position]), core))
    original_draw = atlas_plot.draw_helix

    def selected_view(ax, time, position, core):
        original_draw(ax, time, position, core)
        ax.view_init(elev=25, azim=-65)

    atlas_plot.draw_helix = selected_view
    atlas(OUT, "atlas_selected_helix", items, 3, 3,
          "Fixed-clock benchmark (a-g) and separate cruise references (h-i)")


if __name__ == "__main__":
    main()
