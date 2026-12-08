"""Summarize and pair completed follow-up trials; incomplete runs stay visible."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.output / "manifest.json").read_text())
    stages = {"phase_nominal_model": 30, "phase_matched_model": 15, "same_path_timing": 4}
    rows = []
    for stage, trials_per_seed in stages.items():
        path = args.output / stage / "summary.json"
        data = json.loads(path.read_text()) if path.exists() else []
        print(f"{stage}: {len(data)}/{trials_per_seed * len(manifest['seeds'])} trials")
        rows.extend({"stage": stage, **row} for row in data)
    grouped = defaultdict(list)
    paired = defaultdict(dict)
    for row in rows:
        m = row["metrics"]
        key = (row["stage"], row["case"], row["controller"])
        grouped[key].append(m)
        if row["stage"] in ("phase_nominal_model", "phase_matched_model"):
            paired[(row["case"], row["seed"], row["controller"])][row["stage"]] = m
    summaries = []
    for (stage, case, controller), values in sorted(grouped.items()):
        summaries.append({"stage": stage, "case": case, "controller": controller,
                          "n": len(values),
                          "success_rate": sum(bool(v["tracking_success"]) for v in values) / len(values),
                          "mean_peak_error_m": sum(v["peak_absolute_error_m"] for v in values) / len(values)})
    comparisons = []
    for (case, seed, controller), pair in sorted(paired.items()):
        if len(pair) != 2:
            continue
        a, b = pair["phase_nominal_model"], pair["phase_matched_model"]
        comparisons.append({"case": case, "seed": seed, "controller": controller,
                            "success_nominal_model": int(a["tracking_success"]),
                            "success_matched_model": int(b["tracking_success"]),
                            "peak_error_nominal_m": a["peak_absolute_error_m"],
                            "peak_error_matched_m": b["peak_absolute_error_m"],
                            "peak_error_delta_matched_minus_nominal_m": b["peak_absolute_error_m"] - a["peak_absolute_error_m"]})
    write_csv(args.output / "followup_summary.csv", summaries)
    write_csv(args.output / "matched_model_pairs.csv", comparisons)
    print(f"Saved {len(summaries)} group summaries and {len(comparisons)} matched model pairs in {args.output}")
    print("Interpret phase cases alongside their turn_only and depth_only controls; compare same-path timing by seed.")
    print("These are descriptive results, not evidence of statistical independence or physical validation.")


if __name__ == "__main__":
    main()
