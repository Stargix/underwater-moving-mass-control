"""Summarize independent paired outcomes and report incomplete episodes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    with (a.root / "independent_trials.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    selection = json.loads((a.root / "selection.json").read_text())["selected"]
    pairs = []
    for plant in sorted({r["plant"] for r in rows}):
        for group in ("selected_h10", "shared_h10", "shared_h12"):
            for seed in sorted({int(r["seed"]) for r in rows}):

                def find(pr, group=group, plant=plant, seed=seed):
                    case = selection[pr] if group == "selected_h10" else "shared"
                    h = 12 if group == "shared_h12" else 10
                    found = [
                        r
                        for r in rows
                        if r["plant"] == plant
                        and int(r["seed"]) == seed
                        and r["predictor"] == pr
                        and r["weight_case"] == case
                        and int(r["horizon"]) == h
                    ]
                    if len(found) != 1:
                        raise ValueError(
                            f"Expected exactly one trial: {plant}, {seed}, {pr}, {group}"
                        )
                    return found[0]

                z, c = find("zero"), find("calibrated")
                delta = (
                    float(c["peak_m"]) - float(z["peak_m"])
                    if z["completed"] == "True" and c["completed"] == "True"
                    else None
                )
                pairs.append(
                    {
                        "plant": plant,
                        "group": group,
                        "seed": seed,
                        "zero_completed": z["completed"],
                        "calibrated_completed": c["completed"],
                        "calibrated_minus_zero_peak_m": delta,
                    }
                )
    with (a.root / "independent_pairs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pairs[0], lineterminator="\n")
        w.writeheader()
        w.writerows(pairs)
    rng = np.random.default_rng(42)
    for plant in sorted({r["plant"] for r in pairs}):
        for group in ("selected_h10", "shared_h10", "shared_h12"):
            sub = [r for r in pairs if r["plant"] == plant and r["group"] == group]
            values = np.array(
                [
                    r["calibrated_minus_zero_peak_m"]
                    for r in sub
                    if r["calibrated_minus_zero_peak_m"] is not None
                ]
            )
            if len(values):
                ci = np.quantile(
                    rng.choice(values, (10000, len(values)), replace=True).mean(axis=1),
                    [0.025, 0.975],
                )
                print(
                    plant,
                    group,
                    "complete",
                    len(values),
                    "/",
                    len(sub),
                    "mean mm",
                    round(values.mean() * 1000, 3),
                    "paired bootstrap 95% mm",
                    np.round(ci * 1000, 3).tolist(),
                    flush=True,
                )
            else:
                print(plant, group, "no completed pairs", flush=True)
    print(
        "Intervals are unadjusted descriptive bootstrap intervals; report all failures and multiple comparisons."
    )


if __name__ == "__main__":
    main()
