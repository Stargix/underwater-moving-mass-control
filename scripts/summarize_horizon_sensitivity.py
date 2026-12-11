"""Compare development horizon runs against matched nominal pilot episodes."""

import argparse
import csv
import json
from pathlib import Path


def trial_row(folder, method, plant, horizon):
    report = json.loads((folder / "summary.json").read_text())
    trial = next((folder / "combined").glob("plant_*/*/*"))
    metadata = json.loads((trial / "metadata.json").read_text())
    m = metadata["metrics"]
    return {
        "method": method,
        "plant": plant,
        "horizon": horizon,
        "completed": report[0]["metrics"]["completed"],
        "failure": m["failure"],
        "vertical_peak_cm": 100 * m["position_max_abs_z_m"],
        "vertical_rmse_cm": 100 * m["position_rmse_z_m"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    pilot = Path("outputs/rail-predictor-pilot")
    plants = ["thibault_rov_provisional", "charlie_sensitivity_servo_only"]
    rows = []
    for plant in plants:
        for method in ("zero", "generic", "calibrated"):
            rows.append(trial_row(pilot / method / plant / "combined" / "301", method, plant, 10))
            for h in (8, 12):
                rows.append(trial_row(a.root / method / f"h{h}" / plant, method, plant, h))
    if len(rows) != 18:
        raise ValueError("Expected 18 matched trials")
    with (a.root / "sensitivity.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for plant in plants:
        for h in (8, 10, 12):
            r = [x for x in rows if x["plant"] == plant and x["horizon"] == h]
            print(
                plant,
                "horizon",
                h,
                [(x["method"], round(x["vertical_peak_cm"], 3), x["completed"]) for x in r],
            )


if __name__ == "__main__":
    main()
