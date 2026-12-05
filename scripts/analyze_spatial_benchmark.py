"""Summarize matched controller trials and create success-rate heatmaps."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    results = json.loads((args.experiment / "summary.json").read_text())
    grouped = defaultdict(list)
    paired = defaultdict(dict)
    for row in results:
        key = (row["case"], row["controller"])
        grouped[key].append(row["metrics"]["tracking_success"])
        paired[(row["case"], row["seed"])][row["controller"]] = row["metrics"]
    summary = [{"case": case, "controller": controller, "trials": len(values),
                "success_rate": float(np.mean(values))}
               for (case, controller), values in sorted(grouped.items())]
    controllers = sorted({item["controller"] for item in summary})
    comparisons = []
    if len(controllers) == 2:
        for (case, seed), data in sorted(paired.items()):
            if all(controller in data for controller in controllers):
                first, second = (data[controller] for controller in controllers)
                comparisons.append({
                    "case": case,
                    "seed": seed,
                    "success_difference": (int(second["tracking_success"])
                                           - int(first["tracking_success"])),
                    "peak_error_difference_m": (second["peak_absolute_error_m"]
                                                - first["peak_absolute_error_m"]),
                })
    (args.experiment / "analysis.json").write_text(json.dumps({
        "success_rates": summary,
        "comparison_order": controllers,
        "paired_differences": comparisons,
        "paired_trials": [
            {"case": case, "seed": seed, "controllers": data}
            for (case, seed), data in sorted(paired.items())
        ],
    }, indent=2))
    cases = sorted({item["case"] for item in summary})
    values = np.full((len(controllers), len(cases)), np.nan)
    for row in summary:
        values[controllers.index(row["controller"]), cases.index(row["case"])] = row["success_rate"]
    fig, ax = plt.subplots(figsize=(max(7, len(cases)*.6), 3 + len(controllers)*.3))
    image = ax.imshow(values, vmin=0, vmax=1, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(cases)), cases, rotation=60, ha="right")
    ax.set_yticks(range(len(controllers)), controllers)
    fig.colorbar(image, ax=ax, label="Success rate")
    fig.tight_layout()
    fig.savefig(args.experiment / "success_rates.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
