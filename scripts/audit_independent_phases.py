"""Reanalyse saved independent tuning episodes by time window; no simulation."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path("outputs/rail-independent-tuning-v1")
OUT = ROOT / "audit-phase-v1"
WINDOWS = {
    "startup": (0, 6),
    "descent": (24, 40),
    "turn": (40, 48),
    "ascent": (40, 56),
    "maneuver": (24, 56),
    "post24": (24, 64),
}


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    OUT = parser.parse_args().output
    OUT.mkdir(exist_ok=False)
    selection = json.loads((ROOT / "selection.json").read_text())["selected"]
    if selection != {"zero": "both", "calibrated": "both"}:
        raise ValueError(f"Unexpected selected weights: {selection}")
    paths = sorted(ROOT.glob("development/*/*/h*/*/*/combined/plant_0/*/0/metadata.json"))
    paths += sorted(ROOT.glob("independent/*/*/h*/*/*/combined/plant_0/*/0/metadata.json"))
    if len(paths) != 152:
        raise ValueError(f"Expected 152 saved episodes, found {len(paths)}")
    rows = []
    for idx, path in enumerate(paths, 1):
        phase, predictor, weight, horizon, plant, seed = path.relative_to(ROOT).parts[:6]
        meta = json.loads(path.read_text())
        ref = meta["reference"]
        vehicle = meta["vehicle"]
        if ref.get("cruise_rates"):
            raise ValueError("Unexpected cruise reference")
        with (path.parent / "truth.jsonl").open() as f:
            states = [json.loads(x) for x in f]
        with (path.parent / "actions.jsonl").open() as f:
            actions = [json.loads(x) for x in f]
        t = np.array([s["time_s"] for s in states])
        z = np.array([s["position_world_m"][2] for s in states])
        target = np.full_like(t, float(ref["start"][2]))
        for start, duration, change in ref["depths"]:
            u = np.clip((t - start) / duration, 0, 1)
            target -= change * (10 * u**3 - 15 * u**4 + 6 * u**5)
        err = z - target
        if not np.isclose(np.max(abs(err)), meta["metrics"]["position_max_abs_z_m"], atol=1e-9):
            raise ValueError(f"Global vertical error mismatch: {path}")
        effort = np.array([s["rail_effort_n"] for s in states])
        rail = np.array([s["rail_position_m"] for s in states])
        at = np.array([x["time_s"] for x in actions])
        mot = np.array([x["applied_motors"] for x in actions])
        for name, (start, end) in WINDOWS.items():
            state = (t >= start - 1e-9) & (t <= end + 1e-9)
            act = (at >= start - 1e-9) & (at < end - 1e-9)
            e = err[state]
            motor = mot[act]
            force = effort[state]
            position = rail[state]
            rows.append(
                {
                    "split": phase,
                    "predictor": predictor,
                    "weight": weight,
                    "horizon": int(horizon[1:]),
                    "plant": plant,
                    "seed": int(seed),
                    "window": name,
                    "samples": int(state.sum()),
                    "peak_cm": float(np.max(abs(e)) * 100),
                    "rmse_cm": float(np.sqrt(np.mean(e**2)) * 100),
                    "motor_total_variation": float(np.sum(abs(np.diff(motor, axis=0)))),
                    "motor_saturation_fraction": float(np.mean(abs(motor) >= 0.999)),
                    "rail_peak_abs_effort_n": float(np.max(abs(force))),
                    "rail_mean_abs_effort_n": float(np.mean(abs(force))),
                    "rail_force_limit_fraction": float(
                        np.mean(abs(force) >= 0.999 * vehicle["rail_max_force"])
                    ),
                    "rail_total_travel_m": float(np.sum(abs(np.diff(position)))),
                }
            )
        if idx % 40 == 0:
            print(f"Analysed {idx}/152", flush=True)
    write("phase_trials.csv", rows)
    lookup = {
        (
            r["split"],
            r["predictor"],
            r["weight"],
            r["horizon"],
            r["plant"],
            r["seed"],
            r["window"],
        ): r
        for r in rows
    }
    pairs = []
    for plant in ("thibault_rov_provisional", "charlie_sensitivity_servo_only"):
        for name, weight, horizon in [
            ("shared_h10", "shared", 10),
            ("selected_h10", "both", 10),
            ("shared_h12", "shared", 12),
        ]:
            for seed in range(17001, 17011):
                for window in WINDOWS:
                    a = lookup["independent", "zero", weight, horizon, plant, seed, window]
                    b = lookup["independent", "calibrated", weight, horizon, plant, seed, window]
                    pairs.append(
                        {
                            "plant": plant,
                            "comparison": name,
                            "seed": seed,
                            "window": window,
                            **{
                                f"delta_{k}": b[k] - a[k]
                                for k in (
                                    "peak_cm",
                                    "rmse_cm",
                                    "motor_total_variation",
                                    "motor_saturation_fraction",
                                    "rail_peak_abs_effort_n",
                                    "rail_mean_abs_effort_n",
                                    "rail_force_limit_fraction",
                                    "rail_total_travel_m",
                                )
                            },
                        }
                    )
    write("paired_phases.csv", pairs)
    summary = []
    for plant in ("thibault_rov_provisional", "charlie_sensitivity_servo_only"):
        for comparison in ("shared_h10", "selected_h10", "shared_h12"):
            for window in WINDOWS:
                group = [
                    p
                    for p in pairs
                    if p["plant"] == plant
                    and p["comparison"] == comparison
                    and p["window"] == window
                ]
                vals = np.array([p["delta_peak_cm"] for p in group])
                rmse = np.array([p["delta_rmse_cm"] for p in group])
                summary.append(
                    {
                        "plant": plant,
                        "comparison": comparison,
                        "window": window,
                        "n": len(vals),
                        "peak_delta_mean_mm": float(vals.mean() * 10),
                        "peak_delta_median_mm": float(np.median(vals) * 10),
                        "peak_delta_q25_mm": float(np.quantile(vals, 0.25) * 10),
                        "peak_delta_q75_mm": float(np.quantile(vals, 0.75) * 10),
                        "zero_better": int(np.sum(vals > 0)),
                        "calibrated_better": int(np.sum(vals < 0)),
                        "rmse_delta_mean_mm": float(rmse.mean() * 10),
                        "motor_variation_delta_mean": float(
                            np.mean([p["delta_motor_total_variation"] for p in group])
                        ),
                        "rail_mean_effort_delta_n": float(
                            np.mean([p["delta_rail_mean_abs_effort_n"] for p in group])
                        ),
                    }
                )
    write("paired_summary.csv", summary)
    print("Wrote", len(rows), "phase records and", len(pairs), "paired comparisons to", OUT)


if __name__ == "__main__":
    main()
