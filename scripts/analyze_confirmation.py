"""Summarize a complete preregistered rail predictor confirmation campaign."""

import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.root / "manifest.json").read_text())
    if manifest["phase"] != "reserved-a":
        raise ValueError("Expected the reserved-a manifest")
    rows = []
    for method in manifest["methods"]:
        for plant in manifest["plants"]:
            for case in manifest["cases"]:
                for seed in manifest["seeds"]:
                    base = args.root / method / Path(plant).stem / case / str(seed)
                    report = json.loads((base / "summary.json").read_text())
                    if len(report) != 1:
                        raise ValueError(f"Unexpected number of episodes: {base}")
                    folder = base / case / "plant_0" / str(seed) / "0"
                    metadata = json.loads((folder / "metadata.json").read_text())
                    m, spatial = metadata["metrics"], report[0]["metrics"]
                    if "confirmation_success" not in spatial or "solver_timing_s" not in spatial:
                        raise ValueError(f"Missing confirmation instrumentation: {folder}")
                    complete = bool(spatial["completed"])
                    rows.append(
                        {
                            "method": method,
                            "plant": plant,
                            "case": case,
                            "seed": seed,
                            "completed": complete,
                            "failure": m["failure"],
                            "vertical_peak_m": m["position_max_abs_z_m"] if complete else None,
                            "vertical_rmse_m": m["position_rmse_z_m"] if complete else None,
                            "confirmation_success": spatial["confirmation_success"],
                            "corridor_all_time": spatial["corridor_all_time"],
                            "gates_passed": sum(g["within_tolerance"] for g in spatial["gates"]),
                            "gates_total": len(spatial["gates"]),
                            "solver_p95_s": spatial["solver_timing_s"]["solver_s"]["p95"],
                            "controller_p95_s": spatial["controller_p95_s"],
                        }
                    )
    output = args.root / "analysis"
    output.mkdir(exist_ok=False)
    with (output / "trials.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    lookup = {(x["plant"], x["case"], x["seed"], x["method"]): x for x in rows}
    pairs = []
    for plant in manifest["plants"]:
        for case in manifest["cases"]:
            for other in ("generic", "calibrated"):
                for seed in manifest["seeds"]:
                    a = lookup[plant, case, seed, "zero"]
                    b = lookup[plant, case, seed, other]
                    delta = (
                        a["vertical_peak_m"] - b["vertical_peak_m"]
                        if a["completed"] and b["completed"]
                        else None
                    )
                    pairs.append(
                        {
                            "plant": plant,
                            "case": case,
                            "seed": seed,
                            "contrast": "zero-minus-" + other,
                            "delta_vertical_peak_m": delta,
                            "zero_completed": a["completed"],
                            "other_completed": b["completed"],
                        }
                    )
    with (output / "paired.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pairs[0])
        w.writeheader()
        w.writerows(pairs)
    (output / "README.txt").write_text(
        "Paired differences are descriptive, in metres; negative favours zero. Incomplete episodes are retained with blank differences and must be reported separately. No equivalence or causal claim is established.\n"
    )
    print(f"Saved {len(rows)} trials and {len(pairs)} paired comparisons to {output}")


if __name__ == "__main__":
    main()
