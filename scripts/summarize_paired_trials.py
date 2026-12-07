"""Summarize paired controller differences by plant and maneuver."""

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    rows = json.loads((args.experiment / "summary.json").read_text())
    groups = defaultdict(dict)
    for row in rows:
        key = (row["plant"], row["case"], row["seed"])
        if row["controller"] in groups[key]:
            raise ValueError(f"Duplicate controller trial: {key}")
        groups[key][row["controller"]] = row["metrics"]
    comparisons = defaultdict(list)
    for (plant, case, seed), controllers in groups.items():
        for first, second in combinations(sorted(controllers), 2):
            a, b = controllers[first], controllers[second]
            comparisons[(plant, case, first, second)].append({
                "seed": seed,
                "success_difference": int(b["tracking_success"]) - int(a["tracking_success"]),
                "peak_error_difference_m": b["peak_absolute_error_m"] - a["peak_absolute_error_m"],
            })
    rng = np.random.default_rng(20261207)
    report = []
    for (plant, case, first, second), paired in sorted(comparisons.items()):
        record = {"plant": plant, "case": case, "first": first, "second": second,
                  "paired_trials": paired}
        for field in ("success_difference", "peak_error_difference_m"):
            values = np.asarray([row[field] for row in paired], dtype=float)
            record[field + "_mean"] = float(values.mean())
            if len(values) >= 2 and np.ptp(values) > 0:
                samples = rng.choice(values, size=(2000, len(values)), replace=True).mean(axis=1)
                record[field + "_bootstrap_95"] = np.quantile(samples, [0.025, 0.975]).tolist()
            else:
                record[field + "_bootstrap_95"] = None
        report.append(record)
    output = args.experiment / "paired_statistics.json"
    output.write_text(json.dumps({
        "comparisons": report,
        "note": "Bootstrap assumes independent paired seeds within each fixed plant. "
                "Constant samples have no bootstrap interval; report raw counts.",
    }, indent=2))
    print(f"Wrote {len(report)} comparisons to {output}")


if __name__ == "__main__":
    main()
