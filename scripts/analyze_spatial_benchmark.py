"""Summarize matched controller trials and create success-rate heatmaps."""

import argparse
import json
import re
from collections import defaultdict
from itertools import combinations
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
        plant = row.get("plant", "nominal")
        key = (plant, row["case"], row["controller"])
        grouped[key].append(row["metrics"]["tracking_success"])
        paired[(plant, row["case"], row["seed"])][row["controller"]] = row["metrics"]
    summary = []
    for (plant, case, controller), values in sorted(grouped.items()):
        count = len(values)
        rate = float(np.mean(values))
        # Wilson interval is defined for independent Bernoulli trials. Repeated
        # deterministic runs do not provide independent evidence.
        z = 1.96
        denominator = 1 + z * z / count
        center = (rate + z * z / (2 * count)) / denominator
        radius = z * np.sqrt(rate * (1 - rate) / count + z * z / (4 * count * count)) / denominator
        summary.append(
            {
                "plant": plant,
                "case": case,
                "controller": controller,
                "trials": count,
                "success_rate": rate,
                "wilson_95": [float(center - radius), float(center + radius)],
            }
        )
    controllers = sorted({item["controller"] for item in summary})
    comparisons = []
    for (plant, case, seed), data in sorted(paired.items()):
        for first_name, second_name in combinations(controllers, 2):
            if first_name in data and second_name in data:
                first, second = data[first_name], data[second_name]
                comparisons.append(
                    {
                        "case": case,
                        "plant": plant,
                        "seed": seed,
                        "first_controller": first_name,
                        "second_controller": second_name,
                        "success_difference": (
                            int(second["tracking_success"]) - int(first["tracking_success"])
                        ),
                        "peak_error_difference_m": (
                            second["peak_absolute_error_m"] - first["peak_absolute_error_m"]
                        ),
                    }
                )
    phase_groups = defaultdict(dict)
    phase_pattern = re.compile(r"^(depth_first|turn_first|aligned)(_turn[\d.]+_depth[\d.]+_dir-?1)$")
    for row in results:
        match = phase_pattern.match(row["case"])
        if match:
            key = (row.get("plant", "nominal"), row["seed"], row["controller"], match.group(2))
            phase_groups[key][match.group(1)] = row["metrics"]
    interactions = []
    for (plant, seed, controller, grid), phases in sorted(phase_groups.items()):
        if set(phases) != {"aligned", "depth_first", "turn_first"}:
            continue
        depth_errors = {
            phase: metrics.get("phases", {}).get("depth_1", {}).get("vertical_rmse_m")
            for phase, metrics in phases.items()
        }
        if any(value is None for value in depth_errors.values()):
            continue
        interactions.append({
            "plant": plant, "seed": seed, "controller": controller, "grid": grid,
            "aligned_minus_separated_vertical_rmse_m": depth_errors["aligned"] - (
                depth_errors["depth_first"] + depth_errors["turn_first"]
            ) / 2,
            "phase_vertical_rmse_m": depth_errors,
        })
    (args.experiment / "analysis.json").write_text(
        json.dumps(
            {
                "success_rates": summary,
                "comparison_order": controllers,
                "paired_differences": comparisons,
                "phase_interactions": interactions,
                "paired_trials": [
                    {"plant": plant, "case": case, "seed": seed, "controllers": data}
                    for (plant, case, seed), data in sorted(paired.items())
                ],
            },
            indent=2,
        )
    )
    cases = sorted({(item["plant"], item["case"]) for item in summary})
    values = np.full((len(controllers), len(cases)), np.nan)
    for row in summary:
        values[controllers.index(row["controller"]), cases.index((row["plant"], row["case"]))] = (
            row["success_rate"]
        )
    fig, ax = plt.subplots(figsize=(max(8, len(cases) * 1.0), 7 + len(controllers) * 0.3))
    image = ax.imshow(values, vmin=0, vmax=1, aspect="auto", cmap="viridis")
    labels = [f"{Path(plant).stem}: {case}" for plant, case in cases]
    ax.set_xticks(range(len(cases)), labels, rotation=60, ha="right")
    ax.set_yticks(range(len(controllers)), controllers)
    fig.colorbar(image, ax=ax, label="Success rate")
    fig.subplots_adjust(left=0.3, bottom=0.45, right=0.9, top=0.95)
    fig.savefig(args.experiment / "success_rates.png", dpi=160)
    plt.close(fig)
    pattern = re.compile(r"^(.*)_turn([\d.]+)_depth([\d.]+)_dir(-?1)$")
    settings = json.loads((args.experiment / "settings.json").read_text())
    depth = abs(settings.get("depth_distance", 0.25))
    for plant_index, plant in enumerate(sorted({row["plant"] for row in summary})):
        for controller in controllers:
            matches = [
                (pattern.match(row["case"]), row)
                for row in summary
                if row["plant"] == plant and row["controller"] == controller
            ]
            groups = sorted({(match.group(1), match.group(4)) for match, _ in matches if match})
            for phase, direction in groups:
                subset = [
                    (match, row)
                    for match, row in matches
                    if match and (match.group(1), match.group(4)) == (phase, direction)
                ]
                yaw = sorted({1.875 * 90 / float(match.group(2)) for match, _ in subset})
                vertical = sorted({1.875 * depth / float(match.group(3)) for match, _ in subset})
                grid = np.full((len(vertical), len(yaw)), np.nan)
                for match, row in subset:
                    x = 1.875 * 90 / float(match.group(2))
                    y = 1.875 * depth / float(match.group(3))
                    grid[vertical.index(y), yaw.index(x)] = row["success_rate"]
                fig, ax = plt.subplots(figsize=(6, 4))
                image = ax.imshow(grid, origin="lower", vmin=0, vmax=1, aspect="auto")
                ax.set_xticks(range(len(yaw)), [f"{x:.1f}" for x in yaw])
                ax.set_yticks(range(len(vertical)), [f"{y:.3f}" for y in vertical])
                ax.set(
                    xlabel="Peak course rate (deg/s)",
                    ylabel="Peak vertical rate (m/s)",
                    title=f"{Path(plant).stem} · {phase} · direction {direction}",
                )
                fig.colorbar(image, ax=ax, label="Success rate")
                fig.tight_layout()
                safe_controller = re.sub(r"[^\w.-]", "_", controller)
                fig.savefig(
                    args.experiment
                    / f"frontier_{plant_index}_{Path(plant).stem}_{safe_controller}_{phase}_{direction}.png",
                    dpi=160,
                )
                plt.close(fig)


if __name__ == "__main__":
    main()
