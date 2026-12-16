"""Render reference trajectories without running or evaluating a controller."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rov_mjlab.spatial_benchmark import suite


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("outputs/spatial-references"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, reference in suite().items():
        times = np.linspace(0, reference.duration_s, 300)
        positions = np.array([reference.sample(t)[0] for t in times])
        fig = plt.figure(figsize=(13, 5))
        ax = fig.add_subplot(121, projection="3d")
        ax.plot(*positions.T, color="#14688c")
        ax.scatter(*positions[::30].T, c=times[::30], cmap="viridis", s=18)
        ax.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)",
               title=f"{name} — vertical scale enlarged")
        ax.set_box_aspect((1.5, 1, 0.8))
        ax.locator_params(axis="z", nbins=4)
        profile = fig.add_subplot(222)
        profile.plot(positions[:, 0], positions[:, 1])
        profile.set(xlabel="x (m)", ylabel="y (m)", title="Horizontal")
        profile.axis("equal")
        depth = fig.add_subplot(224)
        depth.plot(times, -positions[:, 2])
        depth.set(xlabel="time (s)", ylabel="depth (m)", title="Depth")
        fig.tight_layout()
        fig.savefig(args.output / f"{name}.png", dpi=140)
        plt.close(fig)
    print(f"Saved {len(suite())} reference plots to {args.output}")


if __name__ == "__main__":
    main()
