"""Plot recorded spatial trials and the reference stored in their metadata."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rov_mjlab.spatial_benchmark import SpatialReference, TimeWarpedReference


def load_reference(data):
    if "base" in data:
        return TimeWarpedReference(
            base=load_reference(data["base"]),
            amplitude_s=data["amplitude_s"],
            name=data["name"],
        )
    data = dict(data)
    for key in ("turns", "depths", "cruise_rates"):
        data[key] = tuple(tuple(item) for item in data.get(key, ()))
    data["start"] = tuple(data["start"])
    return SpatialReference(**data)


def load_rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fig = plt.figure(figsize=(14, 10))
    spatial = fig.add_subplot(221, projection="3d")
    depth = fig.add_subplot(222)
    motors = fig.add_subplot(223)
    rail = fig.add_subplot(224)
    first_reference = None
    for directory in args.trials:
        metadata = json.loads((directory / "metadata.json").read_text())
        reference = load_reference(metadata["reference"])
        if first_reference is None:
            first_reference = metadata["reference"]
            times = np.linspace(0, reference.duration_s, 300)
            target, _ = reference.preview(times)
            spatial.plot(*target.T, color="black", linestyle="--", label="Reference")
            depth.plot(times, -target[:, 2], color="black", linestyle="--", label="Reference")
        elif metadata["reference"] != first_reference:
            raise ValueError("Trials must use the same reference")
        states = load_rows(directory / "truth.jsonl")
        actions = load_rows(directory / "actions.jsonl")
        times = np.asarray([row["time_s"] for row in states])
        position = np.asarray([row["position_world_m"] for row in states])
        label = metadata["controller"]
        spatial.plot(*position.T, label=label)
        depth.plot(times, -position[:, 2], label=label)
        if actions:
            action_times = np.asarray([row["time_s"] for row in actions])
            commands = np.asarray([row["applied_motors"] for row in actions])
            motors.plot(action_times, commands[:, 0], label=f"{label} left")
            motors.plot(action_times, commands[:, 1], linestyle="--", label=f"{label} right")
            rail.plot(
                action_times,
                [row["requested_rail_m"] for row in actions],
                linestyle="--",
                label=f"{label} command",
            )
        rail.plot(times, [row["rail_position_m"] for row in states], label=f"{label} position")
    spatial.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)", title="3D trajectory")
    depth.set(xlabel="Time (s)", ylabel="Depth (m)")
    motors.set(xlabel="Time (s)", ylabel="Normalized motor command")
    rail.set(xlabel="Time (s)", ylabel="Rail position (m)")
    for axis in (spatial, depth, motors, rail):
        axis.legend(fontsize="small")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
