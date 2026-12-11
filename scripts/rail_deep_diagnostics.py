"""Audit existing matched pilot traces and adaptive excitation; never rerun pilots."""

import argparse
import csv
import json
from collections import Counter, deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from run_rail_predictor_study import references

from rov_mjlab.params import load_config

OUT = Path("outputs/rail-deep-diagnostics-v2")
PILOT = Path("outputs/rail-predictor-pilot")
ADAPT = Path("outputs/rail-adaptive-recheck-v1")


def read(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def trial(method, plant, case, seed):
    root = ADAPT if method == "adaptive" else PILOT
    return root / method / plant / case / str(seed) / case / "plant_0" / str(seed) / "0"


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    OUT = parser.parse_args().output
    OUT.mkdir(parents=True, exist_ok=False)
    rows, diagnostic, cap_events = [], [], []
    ref = references()["combined"]
    fig, axes = plt.subplots(4, 2, figsize=(12, 10), sharex=True)
    for j, plant in enumerate(("thibault_rov_provisional", "charlie_sensitivity_servo_only")):
        for method in ("zero", "generic", "calibrated", "adaptive"):
            for seed in (301, 302):
                folder = trial(method, plant, "combined", seed)
                state, action, logs = (
                    read(folder / (x + ".jsonl")) for x in ("truth", "actions", "controller")
                )
                t = np.array([s["time_s"] for s in state[:-1]])
                pos = np.array([s["position_world_m"] for s in state[:-1]])
                target, _ = ref.preview(t)
                error = pos[:, 2] - target[:, 2]
                pitch = np.array([s["roll_pitch_yaw_rad"][1] for s in state[:-1]])
                rail = np.array([s["rail_position_m"] for s in state[:-1]])
                thrust = np.array([s["thrust_n"] for s in state[:-1]])
                desired = np.array([a["requested_rail_m"] for a in action])
                command = np.array([a["requested_motors"] for a in action])
                for start, end in ((24, 26), (40, 42), (40, 48)):
                    mask = (t >= start) & (t < end)
                    rows.append(
                        {
                            "plant": plant,
                            "method": method,
                            "seed": seed,
                            "window": f"{start}-{end} s",
                            "vertical_peak_cm": float(np.max(np.abs(error[mask])) * 100),
                            "vertical_rmse_cm": float(np.sqrt(np.mean(error[mask] ** 2)) * 100),
                            "pitch_mean_deg": float(np.mean(pitch[mask]) * 180 / np.pi),
                            "pitch_peak_abs_deg": float(np.max(np.abs(pitch[mask])) * 180 / np.pi),
                            "rail_mean_mm": float(np.mean(rail[mask]) * 1000),
                            "rail_ref_mean_mm": float(np.mean(desired[mask]) * 1000),
                            "rail_ref_abs_rate_mean_mm_s": float(
                                np.mean(np.abs(np.diff(desired[mask]))) * 50000
                            ),
                            "thrust_mean_n": float(np.mean(thrust[mask].sum(axis=1))),
                            "thrust_diff_mean_n": float(np.mean(thrust[mask, 1] - thrust[mask, 0])),
                            "mean_abs_motor_command": float(np.mean(np.abs(command[mask]))),
                            "motor_command_near_limit_fraction": float(
                                np.mean(np.abs(command[mask]) >= 0.99)
                            ),
                        }
                    )
                if seed == 301 and method in ("zero", "calibrated", "adaptive"):
                    mask_plot = (t >= 20) & (t <= 60)
                    color = {
                        "zero": "tab:blue",
                        "calibrated": "tab:orange",
                        "adaptive": "tab:green",
                    }[method]
                    for ax, series in zip(
                        axes[:, j],
                        (error * 100, pitch * 180 / np.pi, rail * 1000, thrust.sum(axis=1)),
                    ):
                        ax.plot(t[mask_plot], series[mask_plot], color=color, label=method)
                    axes[2, j].plot(
                        t[mask_plot],
                        desired[mask_plot] * 1000,
                        color=color,
                        linestyle="--",
                        alpha=0.6,
                    )
                if method == "adaptive":
                    obs = read(folder / "observations.jsonl")
                    tau = np.array([x["rail_tau_s"] for x in logs])
                    status = Counter(x["rail_adaptation_status"] for x in logs)
                    innovation = np.array(
                        [
                            x["rail_innovation_m"] if x["rail_innovation_m"] is not None else np.nan
                            for x in logs
                        ]
                    )
                    enc = np.array(
                        [
                            x["rail_position_m"] if x["rail_position_m"] is not None else np.nan
                            for x in obs
                        ]
                    )
                    r = np.array([x["reconstructed_rail_reference_m"] for x in logs])
                    # Endpoint means approximate, but do not reproduce, the actual substep mean.
                    x = (r[1:] + r[:-1]) / 2 - enc[:-1]
                    y = enc[1:] - enc[:-1]
                    valid = np.isfinite(x * y) & (np.abs(x) >= 0.0005)
                    cap = tau[1:] >= 0.999

                    def fraction(mask, x=x, y=y):
                        return float(np.mean((x * y < 0)[mask])) if mask.any() else None

                    diagnostic.append(
                        {
                            "plant": plant,
                            "seed": seed,
                            "samples": len(tau),
                            "cap_fraction": float(np.mean(tau >= 0.999)),
                            "cap_arrivals": int(np.sum((tau[1:] >= 0.999) & (tau[:-1] < 0.999))),
                            "opposite_motion_fraction_excited": fraction(valid),
                            "opposite_motion_fraction_at_cap": fraction(valid & cap),
                            "innovation_rmse_mm": float(np.sqrt(np.nanmean(innovation**2)) * 1000),
                            "statuses": json.dumps(status, sort_keys=True),
                        }
                    )
                    # Replay the actual estimator's window, including the exact substep
                    # slew reconstruction. A value at i uses the interval ending at i.
                    cfg = load_config("configs/thibault_rov_provisional.yaml")
                    substeps = round((1 / cfg.control_hz) / cfg.timestep)
                    increment = cfg.rail_reference_slew_rate * cfg.timestep
                    history = deque(maxlen=100)
                    for i in range(2, len(tau)):
                        reason = logs[i]["rail_adaptation_status"]
                        if reason in ("near_stop", "invalid_timestamp", "invalid_encoder"):
                            history.clear()
                            continue
                        if not np.isfinite(enc[i - 1 : i + 1]).all():
                            continue
                        v = r[i - 2]
                        samples = []
                        for _ in range(substeps):
                            v += float(np.clip(r[i - 1] - v, -increment, increment))
                            samples.append(v)
                        xx = float(np.mean(samples) - enc[i - 1])
                        yy = float(enc[i] - enc[i - 1])
                        if abs(xx) < 0.0005:
                            continue
                        history.append((xx, yy))
                        if tau[i] >= 0.999 and tau[i - 1] < 0.999:
                            a = np.asarray(history)
                            energy = float(a[:, 0] @ a[:, 0])
                            raw = float(a[:, 0] @ a[:, 1] / energy) if energy else None
                            cap_events.append(
                                {
                                    "plant": plant,
                                    "seed": seed,
                                    "time_s": float(t[i]),
                                    "samples": len(a),
                                    "raw_alpha": raw,
                                    "clamp_alpha": float(1 - np.exp(-0.02)),
                                    "opposite_samples": int(np.sum(a[:, 0] * a[:, 1] < 0)),
                                    "energy": energy,
                                }
                            )
    for j in range(2):
        axes[0, j].set_title(("Nominal", "Soft servo")[j] + ", seed 301")
        axes[0, j].legend(fontsize=8)
        for ax in axes[:, j]:
            ax.axvspan(40, 48, color="grey", alpha=0.12)
            ax.grid(alpha=0.25)
        axes[-1, j].set_xlabel("time (s)")
    for ax, label in zip(
        axes[:, 0],
        ("vertical error (cm)", "pitch (deg)", "rail position / target (mm)", "total thrust (N)"),
    ):
        ax.set_ylabel(label)
    fig.tight_layout()
    fig.savefig(OUT / "matched_traces.png", dpi=180)
    plt.close(fig)
    write_csv(OUT / "paired_windows.csv", rows)
    write_csv(OUT / "adaptive_pilot.csv", diagnostic)
    if cap_events:
        write_csv(OUT / "adaptive_cap_events.csv", cap_events)
    seqrows = []
    for path in sorted(Path("outputs/rail-prediction-validation-v1").glob("*.npz")):
        d = np.load(path)
        data = d["measurements"]
        tau = d["tau_s"]
        x = (data[:, 2] + data[:, 3]) / 2 - data[:, 0]
        y = data[:, 1] - data[:, 0]
        mask = np.abs(x) >= 0.0005
        seqrows.append(
            {
                "sequence": path.stem,
                "cap_fraction": float(np.mean(tau >= 0.999)),
                "excited_samples": int(mask.sum()),
                "opposite_fraction": float(np.mean((x * y < 0)[mask])),
                "alpha_unclipped": float(np.dot(x[mask], y[mask]) / np.dot(x[mask], x[mask])),
            }
        )
    write_csv(OUT / "adaptive_sequences.csv", seqrows)
    (OUT / "protocol.json").write_text(
        json.dumps(
            {
                "scope": "pilot combined, paired same seed and plant; exploratory",
                "window_s": [40, 48],
                "adaptation_x": "approximate mean of reconstructed reference endpoints; logged innovation comes from actual internal estimator",
                "cap_events": "causal rolling-window reconstruction with exact slew substeps; raw least-squares alpha is compared with clamp threshold; reconstructs only available samples since tick 2",
                "limitations": "Motion opposite instantaneous reference is not proof of cause of a 100-sample fitted cap; comparison is observational. No causal claim about phase lead. Encoder noise was zero.",
                "sequences": "existing noise-free independent servo sequences; alpha is global unbounded OLS, not windowed estimate",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
