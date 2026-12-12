"""Inspect saved traces at peak vertical error in selected windows."""

import csv
import json
from pathlib import Path

import numpy as np
from plot_spatial_trial import load_reference

ROOT = Path("outputs/rail-nocturna-acotada-v1")
OUT = Path("outputs/rail-paper-figures-v2")


def main():
    with (ROOT / "trials.csv").open(newline="") as f:
        trials = list(csv.DictReader(f))
    rows = []
    for trial in trials:
        case = trial["case"]
        if case not in ("overlap_left", "progressive_spiral"):
            continue
        seed = trial["seed"]
        plant = Path(trial["plant"]).stem
        folder = (
            ROOT
            / "trials"
            / case
            / plant
            / trial["predictor"]
            / trial["weight"]
            / f"h{trial['horizon']}"
            / seed
            / case
            / "plant_0"
            / seed
            / "0"
        )
        meta = json.loads((folder / "metadata.json").read_text())
        ref = load_reference(meta["reference"])
        with (folder / "truth.jsonl").open() as f:
            states = [json.loads(line) for line in f]
        t = np.array([s["time_s"] for s in states])
        z = np.array([s["position_world_m"][2] for s in states])
        target = ref.start[2] - np.array([ref._components(x)[4] for x in t])
        error = z - target
        window = ((t >= 16) & (t <= 56)) if case == "overlap_left" else (t > 56)
        index = np.flatnonzero(window)[np.argmax(abs(error[window]))]
        state = states[index]
        rail = state["rail_position_m"]
        limits = meta["vehicle"]["rail_range"]
        rows.append(
            {
                "case": case,
                "plant": plant,
                "predictor": trial["predictor"],
                "seed": int(seed),
                "time_s": t[index],
                "vertical_error_cm": 100 * error[index],
                "rail_position_mm": 1000 * rail,
                "distance_nearest_stop_mm": 1000 * min(rail - limits[0], limits[1] - rail),
                "pitch_deg": np.rad2deg(state["roll_pitch_yaw_rad"][1]),
                "rail_effort_n": state["rail_effort_n"],
                "rail_speed_mm_s": 1000 * state["rail_velocity_m_s"],
            }
        )
    if len(rows) != 120:
        raise ValueError(f"Expected 120 traces, found {len(rows)}")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "failure_window_peaks.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for case in ("overlap_left", "progressive_spiral"):
        sub = [r for r in rows if r["case"] == case]
        print(
            case,
            "traces",
            len(sub),
            "peak time range",
            min(r["time_s"] for r in sub),
            max(r["time_s"] for r in sub),
            "peak error over 4cm",
            sum(abs(r["vertical_error_cm"]) > 4 for r in sub),
            "rail within 2mm of stop at peak",
            sum(r["distance_nearest_stop_mm"] <= 2 for r in sub),
            "peak distance mm median",
            round(float(np.median([r["distance_nearest_stop_mm"] for r in sub])), 3),
            flush=True,
        )


if __name__ == "__main__":
    main()
