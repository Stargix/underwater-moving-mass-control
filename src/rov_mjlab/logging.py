from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .params import resolved_config


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def save_run(
    output_root: Path,
    scenario: str,
    cfg_path: Path,
    states: list[dict[str, Any]],
    meta: dict[str, Any],
) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = output_root / f"{stamp}_{scenario}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.yaml").write_text(
        yaml.safe_dump(resolved_config(cfg_path), sort_keys=False), encoding="utf-8"
    )
    rows = []
    for state in states:
        rows.append(
            {
                k: json.dumps(_jsonable(v)) if isinstance(v, np.ndarray) else v
                for k, v in state.items()
            }
        )
    if rows:
        with (out / "trajectory.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = {
        **meta,
        "scenario": scenario,
        "samples": len(states),
        "duration_s": states[-1]["time_s"] if states else 0.0,
    }
    (out / "summary.json").write_text(json.dumps(_jsonable(summary), indent=2), encoding="utf-8")
    if states:
        _save_plot(out / "trajectory.png", states)
    return out


def _save_plot(path: Path, states: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.array([s["time_s"] for s in states], dtype=float)
    p = np.stack([s["position_world_m"] for s in states])
    rpy = np.rad2deg(np.stack([s["roll_pitch_yaw_rad"] for s in states]))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    axes[0, 0].plot(p[:, 0], p[:, 1])
    axes[0, 0].set(xlabel="x (m)", ylabel="y (m)", title="Top view")
    axes[0, 0].axis("equal")
    axes[0, 1].plot(t, -p[:, 2])
    axes[0, 1].set(xlabel="time (s)", ylabel="depth (m)", title="Depth (+ down)")
    for i, name in enumerate(("roll", "pitch", "yaw")):
        axes[1, 0].plot(t, rpy[:, i], label=name)
    axes[1, 0].set(xlabel="time (s)", ylabel="angle (deg)", title="Attitude")
    axes[1, 0].legend()
    thrust = np.stack([s["thrust_n"] for s in states])
    for i in range(thrust.shape[1]):
        axes[1, 1].plot(t, thrust[:, i], label=f"motor {i + 1}")
    axes[1, 1].set(xlabel="time (s)", ylabel="thrust (N)", title="Thrusters")
    axes[1, 1].legend()
    fig.savefig(path, dpi=140)
    plt.close(fig)
