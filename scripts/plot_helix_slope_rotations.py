"""Render three descent slopes at four horizontal orientations."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from generate_helix_candidates import make_candidate

OUT = Path("outputs/helix-slope-rotations")
SLOPES = (("1", .004), ("1.5", .006), ("2", .008))
ROTATIONS = (0, 90, 180, 270)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(14, 10), layout="constrained")
    for row, (label, descent) in enumerate(SLOPES):
        time, pos, vel, core_start, core_end = make_candidate(.78, descent, 360)
        for column, rotation in enumerate(ROTATIONS):
            theta = np.deg2rad(rotation)
            matrix = np.array([[np.cos(theta), -np.sin(theta)],
                               [np.sin(theta), np.cos(theta)]])
            point = pos.copy()
            point[:, :2] = pos[:, :2] @ matrix.T
            velocity = vel.copy()
            velocity[:, :2] = vel[:, :2] @ matrix.T
            np.savez_compressed(OUT / f"helix_{label.replace('.', '_')}_rot{rotation}.npz",
                                time_s=time, position_m=point, velocity_m_s=velocity,
                                core_s=[core_start, core_end])
            q = point * [1, 1, -1]
            ax = fig.add_subplot(3, 4, row*4+column+1, projection="3d")
            for a, b, color, style in zip((0,core_start,core_end),
                                          (core_start,core_end,time[-1]),
                                          (".4","#b34c00",".4"), ("--","-","-.")):
                keep = (time >= a) & (time <= b)
                ax.plot(*q[keep].T, color=color, ls=style, lw=1.7)
            ax.scatter(*q[0], color="black", s=17)
            ax.scatter(*q[-1], color="black", marker="s", s=17)
            ax.set(xlim=(-2,2), ylim=(-2,2), zlim=(.25,0),
                   xlabel="X (m)", ylabel="Y (m)")
            ax.set_box_aspect((4,4,2))
            ax.view_init(elev=25, azim=-65)
            ax.tick_params(labelsize=7, pad=0)
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.set_major_locator(MaxNLocator(3))
            ax.set_title(f"{label}  |  rotation {rotation} deg  |  descent {-pos[-1,2]*100:.0f} cm",
                         fontsize=10)
    fig.suptitle("Same axes in all panels - depth display scale x8 ? circle start, square finish",
                 fontsize=12)
    fig.savefig(OUT / "helix_slope_rotations.pdf")
    fig.savefig(OUT / "helix_slope_rotations.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
