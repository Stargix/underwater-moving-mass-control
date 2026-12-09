"""Analyze paired CUDA trials of the selected helix."""
import json
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("outputs/selected-helix-v1")
OUT = Path("outputs/selected-helix-analysis-v1")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    fig = plt.figure(figsize=(9, 4.8), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.2), wspace=.28)
    ax = fig.add_subplot(grid[:, 0], projection="3d")
    err = fig.add_subplot(grid[0, 1])
    rail = fig.add_subplot(grid[1, 1], sharex=err)
    for plant, color in (("nominal", "#0072B2"), ("slow_rate", "#D55E00")):
        report = json.loads((ROOT / plant / "summary.json").read_text())
        for item in report["results"]:
            seed = item["seed"]
            path = ROOT / plant / f"prescribed_helix-envelope_constant-{seed}" / "trace.npz"
            with np.load(path) as data:
                projected, t = data["projected"], data["times_s"]
                finish = item["actual_finish_s"]
                mask = t <= finish if finish is not None else np.ones(len(t), dtype=bool)
                cross, vertical = projected[mask, 1], projected[mask, 2]
                row = dict(plant=plant, seed=seed, finish_s=finish,
                           simulation_error=item["simulation_error"],
                           peak_cross_cm=float(100*np.max(cross)),
                           peak_vertical_cm=float(100*np.max(np.abs(vertical))),
                           cross_rmse_cm=item["cross_rmse_cm"],
                           vertical_rmse_cm=item["vertical_rmse_cm"],
                           corridor_all=bool(np.all(cross<=.05) and np.all(np.abs(vertical)<=.04)),
                           solver_residual_max=item["solver_residual_max"])
                rows.append(row)
                if seed == 501:
                    position = data["position_m"]
                    target = data["target_m"]
                    if plant == "nominal":
                        ax.plot(target[:,0], target[:,1], -target[:,2], color=".25", ls=":", label="Reference")
                    ax.plot(position[:,0], position[:,1], -position[:,2], color=color, label=plant)
                    err.plot(t, 100*projected[:,2], color=color, label=plant)
                    rail.plot(t,1000*data["rail_m"],color=color)
    assert len(rows)==16 and len({(r["plant"],r["seed"]) for r in rows})==16
    ax.set(xlabel="X (m)", ylabel="Y (m)")
    ax.set_zticks([3.0, 3.1, 3.2])
    ax.tick_params(labelsize=7)
    ax.invert_zaxis()
    ax.set_box_aspect((1,1,1))
    ax.legend(fontsize=8)
    err.axhline(4,color=".5",ls=":")
    err.axhline(-4,color=".5",ls=":")
    err.set_ylabel("Vertical error (cm)")
    err.legend(fontsize=8)
    rail.set(xlabel="Time (s)",ylabel="Carriage (mm)")
    for a in (err,rail):
        a.grid(alpha=.2)
    fig.savefig(OUT/"selected_helix_tracking.pdf")
    fig.savefig(OUT/"selected_helix_tracking.png",dpi=200)
    plt.close(fig)
    with (OUT/"trials.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary={}
    for plant in ("nominal","slow_rate"):
        trials=[r for r in rows if r["plant"]==plant]
        summary[plant]=dict(completed=sum(r["finish_s"] is not None for r in trials),
                            corridor_all=sum(r["corridor_all"] for r in trials),
                            simulation_errors=sum(r["simulation_error"]!=0 for r in trials),
                            mean_cross_rmse_cm=float(np.mean([r["cross_rmse_cm"] for r in trials])),
                            mean_vertical_rmse_cm=float(np.mean([r["vertical_rmse_cm"] for r in trials])),
                            max_cross_cm=max(r["peak_cross_cm"] for r in trials),
                            max_vertical_cm=max(r["peak_vertical_cm"] for r in trials),
                            max_solver_residual=max(r["solver_residual_max"] for r in trials))
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
