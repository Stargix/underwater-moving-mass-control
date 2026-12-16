"""Load saved simulator runs for playback without rerunning the simulation."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .params import ROVCfg, ThrusterCfg, load_config
from .references import (
    ArcDescentManeuver,
    Maneuver,
    ManeuverBenchmark,
    RetimedManeuver,
    SReversalManeuver,
    StraightDepthManeuver,
)


@dataclass
class ReplayTrial:
    vehicle: ROVCfg
    reference: object
    states: list[dict]
    controller_log: list[dict]
    controller: str


@dataclass
class RecordedPath:
    """A demo's recorded path, used as its reference line during playback."""

    times: np.ndarray
    positions: np.ndarray

    def preview(self, times):
        query = np.asarray(times, dtype=float)
        positions = np.column_stack([
            np.interp(query, self.times, self.positions[:, axis]) for axis in range(3)
        ])
        velocities = np.column_stack([
            np.gradient(self.positions[:, axis], self.times) for axis in range(3)
        ])
        velocity = np.column_stack([
            np.interp(query, self.times, velocities[:, axis]) for axis in range(3)
        ])
        return positions, velocity


def _reference(data: dict):
    if "base" in data:
        return RetimedManeuver(_reference(data["base"]), **{
            k: v for k, v in data.items() if k != "base"
        })
    classes = (
        Maneuver, StraightDepthManeuver, ManeuverBenchmark,
        ArcDescentManeuver, SReversalManeuver,
    )
    for cls in classes:
        fields = cls.__dataclass_fields__
        if set(data) == set(fields):
            return cls(**data)
    raise ValueError("Saved trial has an unknown reference format")


def _load_trial(directory: Path) -> ReplayTrial:
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    vehicle_data = metadata["vehicle"]
    vehicle_data["thrusters"] = tuple(ThrusterCfg(**thruster) for thruster in vehicle_data["thrusters"])
    for key in (
        "buoyancy_center", "radii", "total_inertia", "moving_dimensions", "rail_range",
        "added_mass", "drag_linear_v", "drag_quadratic_v", "drag_linear_w",
        "drag_quadratic_w", "current", "initial_position", "thrust_command_knots",
        "thrust_force_knots", "visual_mesh_scale", "visual_mesh_offset",
        "visual_mesh_rotation_deg",
    ):
        if key in vehicle_data:
            vehicle_data[key] = tuple(vehicle_data[key])
    states = [json.loads(line) for line in (directory / "truth.jsonl").read_text(encoding="utf-8").splitlines() if line]
    log_path = directory / "controller.jsonl"
    controller_log = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line] if log_path.exists() else []
    if not states:
        raise ValueError(f"No recorded states found in {directory}")
    return ReplayTrial(
        vehicle=ROVCfg(**vehicle_data),
        reference=_reference(metadata["reference"]),
        states=states,
        controller_log=controller_log,
        controller=metadata.get("controller", "saved trial"),
    )


def _load_demo(directory: Path) -> ReplayTrial:
    # Legacy demo exports store the resolved config but keep mesh paths relative
    # to the project's configs directory, where those assets remain available.
    project_configs = Path(__file__).resolve().parents[2] / "configs"
    cfg = load_config(directory / "config.yaml", visual_mesh_base=project_configs)
    states = []
    with (directory / "trajectory.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            state = {}
            for key, value in row.items():
                try:
                    state[key] = json.loads(value) if value and value[:1] in "[{" else float(value)
                except (ValueError, TypeError):
                    state[key] = value
            states.append(state)
    if not states:
        raise ValueError(f"No recorded states found in {directory}")
    times = np.asarray([state["time_s"] for state in states], dtype=float)
    positions = np.asarray([state["position_world_m"] for state in states], dtype=float)
    return ReplayTrial(cfg, RecordedPath(times, positions), states, [], "scripted demo")


def load_recording(path: str | Path) -> ReplayTrial:
    directory = Path(path).expanduser().resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"Recording directory not found: {directory}")
    if (directory / "metadata.json").is_file():
        return _load_trial(directory)
    if (directory / "trajectory.csv").is_file() and (directory / "config.yaml").is_file():
        return _load_demo(directory)
    raise ValueError("Expected a saved track trial or demo output directory")
