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
    indexed = {(r["stage"], r["case"], r["seed"], r["controller"]): r["metrics"] for r in rows}
    interactions = []
    timing = []
    for row in rows:
        stage, case, seed, controller = (row[k] for k in ("stage", "case", "seed", "controller"))
        if stage.startswith("phase_") and not case.endswith(("_turn_only", "_depth_only")):
            turn = indexed.get((stage, case + "_turn_only", seed, controller))
            depth = indexed.get((stage, case + "_depth_only", seed, controller))
            if turn is not None and depth is not None:
                combined = row["metrics"]
                isolated_pass = bool(turn["tracking_success"] and depth["tracking_success"])
                interactions.append({"stage": stage, "case": case, "seed": seed,
                    "controller": controller, "turn_success": int(turn["tracking_success"]),
                    "depth_success": int(depth["tracking_success"]),
                    "combined_success": int(combined["tracking_success"]),
                    "isolated_pass_combined_fail": int(isolated_pass and not combined["tracking_success"])})
        if stage == "same_path_timing" and case == "spatial_s":
            other = indexed.get((stage, "spatial_s_variable_speed", seed, controller))
            if other is not None:
                base = row["metrics"]
                timing.append({"seed": seed, "controller": controller,
                    "success_original": int(base["tracking_success"]),
                    "success_variable": int(other["tracking_success"]),
                    "peak_error_original_m": base["peak_absolute_error_m"],
                    "peak_error_variable_m": other["peak_absolute_error_m"],
                    "peak_error_delta_variable_minus_original_m": other["peak_absolute_error_m"] - base["peak_absolute_error_m"]})
    write_csv(args.output / "phase_interactions.csv", interactions)
    write_csv(args.output / "timing_pairs.csv", timing)
    print(f"Saved {len(interactions)} phase triplets and {len(timing)} timing pairs")
    write_csv(args.output / "followup_summary.csv", summaries)
    write_csv(args.output / "matched_model_pairs.csv", comparisons)
    print(f"Saved {len(summaries)} group summaries and {len(comparisons)} matched model pairs in {args.output}")
    print("Interpret phase cases alongside their turn_only and depth_only controls; compare same-path timing by seed.")
    print("These are descriptive results, not evidence of statistical independence or physical validation.")


if __name__ == "__main__":
    main()
