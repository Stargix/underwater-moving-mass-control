"""Audit stored corridor outcomes and matched phase differences without simulation."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from plot_spatial_trial import load_reference

ROOT = Path("outputs/rail-nocturna-acotada-v1")
OUT = ROOT / "audit-phase-v1"


def write_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=False)
    with (ROOT / "trials.csv").open(newline="") as stream:
        trials = list(csv.DictReader(stream))
    if len(trials) != 240:
        raise ValueError(f"Expected 240 trials, found {len(trials)}")
    references = {}
    records = []
    for index, trial in enumerate(trials, 1):
        case, seed = trial["case"], trial["seed"]
        folder = (
            ROOT
            / "trials"
            / case
            / Path(trial["plant"]).stem
            / trial["predictor"]
            / trial["weight"]
            / f"h{trial['horizon']}"
            / seed
            / case
            / "plant_0"
            / seed
            / "0"
        )
        metadata = json.loads((folder / "metadata.json").read_text())
        spatial = json.loads((folder / "spatial_metrics.json").read_text())
        with (folder / "truth.jsonl").open() as stream:
            states = [json.loads(line) for line in stream]
        times = np.array([state["time_s"] for state in states])
        positions = np.array([state["position_world_m"] for state in states])
        if case not in references:
            reference = load_reference(metadata["reference"])
            target, velocity = reference.preview(times)
            speed = np.linalg.norm(velocity[:, :2], axis=1)
            valid = speed > 1e-8
            tangent = np.zeros_like(velocity[:, :2])
            tangent[valid] = velocity[valid, :2] / speed[valid, None]
            first = int(np.flatnonzero(valid)[0])
            tangent[:first] = tangent[first]
            for i in range(first + 1, len(times)):
                if not valid[i]:
                    tangent[i] = tangent[i - 1]
            references[case] = (times, target, tangent, metadata["reference"])
        original_times, target, tangent, ref_meta = references[case]
        if metadata["reference"] != ref_meta or not np.allclose(
            times, original_times, atol=1e-9, rtol=0
        ):
            raise ValueError(f"Unexpected reference or time grid: {folder}")
        error = positions - target
        lateral = -error[:, 0] * tangent[:, 1] + error[:, 1] * tangent[:, 0]
        along = error[:, 0] * tangent[:, 0] + error[:, 1] * tangent[:, 1]
        lat_bad = np.abs(lateral) > 0.05
        z_bad = np.abs(error[:, 2]) > 0.04
        violation = lat_bad | z_bad
        if not np.isclose(
            np.mean(violation), spatial["corridor_violation_fraction_all_time"], atol=1e-12
        ):
            raise ValueError(f"Corridor mismatch: {folder}")
        gate_failed = any(not gate["within_tolerance"] for gate in spatial["gates"])
        rec = {
            "case": case,
            "plant": trial["plant"],
            "predictor": trial["predictor"],
            "seed": seed,
            "completed": spatial["completed"],
            "corridor_violation": bool(violation.any()),
            "gate_failed": gate_failed,
            "both": bool(violation.any() and gate_failed),
            "lateral_violation": bool(lat_bad.any()),
            "vertical_violation": bool(z_bad.any()),
            "diagnostic_along_gt_10cm": bool((np.abs(along) > 0.1).any()),
            "first_violation_s": float(times[np.flatnonzero(violation)[0]])
            if violation.any()
            else None,
            "max_lateral_cm": float(np.max(abs(lateral)) * 100),
            "max_vertical_cm": float(np.max(abs(error[:, 2])) * 100),
            "max_along_cm": float(np.max(abs(along)) * 100),
        }
        # Disjoint windows describe occurrence; an episode may violate several windows.
        for name, mask in [
            ("startup", times < 16),
            ("active", (times >= 16) & (times <= 56)),
            ("final", times > 56),
        ]:
            rec[f"{name}_corridor"] = bool(np.any(violation & mask))
            rec[f"{name}_lateral"] = bool(np.any(lat_bad & mask))
            rec[f"{name}_vertical"] = bool(np.any(z_bad & mask))
        records.append(rec)
        if index % 40 == 0:
            print(f"Audited {index}/{len(trials)} episodes", flush=True)
    write_csv("corridor_trials.csv", records)
    with (ROOT / "paired_by_phase.csv").open(newline="") as stream:
        pairs = list(csv.DictReader(stream))
    grouped = defaultdict(list)
    for row in pairs:
        if row["delta_m"]:
            grouped[(row["case"], row["plant"], row["comparison"], row["phase_metric"])].append(
                float(row["delta_m"]) * 1000
            )
    summaries = []
    for key, values in sorted(grouped.items()):
        v = np.array(values)
        summaries.append(
            dict(zip(("case", "plant", "comparison", "phase_metric"), key, strict=True))
            | {
                "paired_count": len(v),
                "mean_mm": float(np.mean(v)),
                "median_mm": float(np.median(v)),
                "std_mm": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                "q25_mm": float(np.quantile(v, 0.25)),
                "q75_mm": float(np.quantile(v, 0.75)),
                "min_mm": float(np.min(v)),
                "max_mm": float(np.max(v)),
                "zero_lower": int(np.sum(v > 0)),
                "tie": int(np.sum(v == 0)),
                "other_lower": int(np.sum(v < 0)),
            }
        )
    write_csv("paired_distribution.csv", summaries)
    counts = Counter()
    for row in records:
        for key in (
            "corridor_violation",
            "gate_failed",
            "both",
            "lateral_violation",
            "vertical_violation",
            "startup_corridor",
            "active_corridor",
            "final_corridor",
            "startup_lateral",
            "active_lateral",
            "final_lateral",
            "startup_vertical",
            "active_vertical",
            "final_vertical",
        ):
            counts[key] += int(row[key])
    (OUT / "counts.json").write_text(json.dumps(dict(counts), indent=2) + "\n")
    print(json.dumps(dict(counts), indent=2), flush=True)


if __name__ == "__main__":
    main()
