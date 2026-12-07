"""Pair combined trials with their matched isolated maneuver controls."""

import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    rows = json.loads((args.experiment / "summary.json").read_text())
    indexed = {}
    for row in rows:
        key = (row["plant"], row["seed"], row["controller"], row["case"])
        if key in indexed:
            raise ValueError(f"Duplicate trial key: {key}")
        indexed[key] = row
    result = []
    for (plant, seed, controller, case), row in sorted(indexed.items()):
        if case.endswith(("_turn_only", "_depth_only")):
            continue
        turn = indexed.get((plant, seed, controller, case + "_turn_only"))
        depth = indexed.get((plant, seed, controller, case + "_depth_only"))
        if turn is None or depth is None:
            continue
        combined_metrics = row["metrics"]
        turn_success = turn["metrics"]["tracking_success"]
        depth_success = depth["metrics"]["tracking_success"]
        result.append({
            "plant": plant, "seed": seed, "controller": controller, "case": case,
            "combined_success": combined_metrics["tracking_success"],
            "turn_success": turn_success, "depth_success": depth_success,
            "both_isolated_success": turn_success and depth_success,
            "combined_depth_rmse_m": combined_metrics.get("phases", {}).get(
                "depth_1", {}).get("vertical_rmse_m"),
            "isolated_depth_rmse_m": depth["metrics"].get("phases", {}).get(
                "depth_1", {}).get("vertical_rmse_m"),
            "combined_turn_cross_rmse_m": combined_metrics.get("phases", {}).get(
                "turn_1", {}).get("cross_track_rmse_m"),
            "isolated_turn_cross_rmse_m": turn["metrics"].get("phases", {}).get(
                "turn_1", {}).get("cross_track_rmse_m"),
            "combined_shard": row.get("shard"),
            "turn_shard": turn.get("shard"), "depth_shard": depth.get("shard"),
        })
    if not result:
        raise ValueError("No matched combined and isolated trials were found")
    output = args.experiment / "isolated_comparisons.csv"
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=result[0].keys())
        writer.writeheader()
        writer.writerows(result)
    print(f"Wrote {len(result)} matched comparisons to {output}")


if __name__ == "__main__":
    main()
