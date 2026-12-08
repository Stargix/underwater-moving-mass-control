"""Summarize the paired cruise speed study and export its plots."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHODS=("fixed","envelope_constant","adaptive_speed","adaptive_speed_trim")
CASES=("straight_dive","curved_dive","curved_near_stop")
LABELS=("Fixed 0.18 m/s","Envelope constant","Adaptive speed","Adaptive speed + trim")
COLORS=("#777777","#0072B2","#009E73","#D55E00")

def save(fig,folder,name):
    for ext in ("png","pdf"):
        fig.savefig(folder/f"{name}.{ext}",dpi=190)
    plt.close(fig)

def spatial_metrics(path):
    # Sample by first passage at equal arc distances rather than by elapsed time.
    with np.load(path) as trace:
        projection=trace["projected"]
        length=trace["planned_s_m"][-1]
    progress,idx=np.unique(np.maximum.accumulate(projection[:,0]),return_index=True)
    covered=min(progress[-1],.99*length)
    distance=np.linspace(0,covered,301)
    cross=np.interp(distance,progress,projection[idx,1])
    vertical=np.interp(distance,progress,projection[idx,2])
    return {"cross_rmse_cm":float(100*np.sqrt(np.mean(cross**2))),
            "vertical_rmse_cm":float(100*np.sqrt(np.mean(vertical**2))),
            "fraction_in_corridor":float(np.mean((cross<=.05)&(np.abs(vertical)<=.04)))}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    rows=json.loads((a.data/"summary.json").read_text())
    by=defaultdict(dict)
    for r in rows:
        archive=a.data/f"{r['case']}-{r['method']}-{r['seed']}"/"trace.npz"
        r.update(spatial_metrics(archive))
        k=r["case"],r["method"]
        if r["seed"] in by[k]:
            raise ValueError("Duplicate replicate")
        by[k][r["seed"]]=r
    lines=["# Cruise speed comparison","",
           "Errors and corridor fractions use 301 equally spaced progress samples through 99% of the route, or the furthest progress reached on an incomplete trial.","",
           "| Route | Schedule | Finish | Finish time (s) | Vertical RMSE (cm) | Lateral RMSE (cm) | In corridor |",
           "|---|---|---:|---:|---:|---:|---:|"]
    def mean(rs,key):
        values=[r[key] for r in rs if r[key] is not None]
        return np.mean(values) if values else np.nan
    pairs=[]
    figure,axes=plt.subplots(1,3,figsize=(11,3.8),layout="constrained",sharey=True)
    for case,ax in zip(CASES,axes,strict=True):
        for label,color,method in zip(LABELS,COLORS,METHODS,strict=True):
            records=by[case,method]
            base=by[case,"envelope_constant"]
            if len(records)!=3 or records.keys()!=base.keys():
                raise ValueError("Incomplete paired cohort")
            rs=list(records.values())
            finishes=sum(r["actual_finish_s"] is not None for r in rs)
            lines.append(f"| {case.replace('_',' ')} | {label} | {finishes}/3 | "
                         f"{mean(rs,'actual_finish_s'):.2f} | {mean(rs,'vertical_rmse_cm'):.2f} | "
                         f"{mean(rs,'cross_rmse_cm'):.2f} | {100*mean(rs,'fraction_in_corridor'):.1f}% |")
            time=[r["actual_finish_s"] for r in rs]
            y=[r["vertical_rmse_cm"] for r in rs]
            for r,x,z in zip(rs,time,y,strict=True):
                ax.scatter(r["planned_duration_s"]+2 if x is None else x,z,
                           marker="x" if x is None else "o",color=color,s=24)
            ax.plot([],[],marker="o",linestyle="none",label=label,color=color)
            if method=="envelope_constant":
                continue
            for seed,r in sorted(records.items()):
                b=base[seed]
                dt=(r["actual_finish_s"]-b["actual_finish_s"]
                    if r["actual_finish_s"] is not None and b["actual_finish_s"] is not None else None)
                pairs.append([case,method,seed,dt,r["vertical_rmse_cm"]-b["vertical_rmse_cm"],
                              r["cross_rmse_cm"]-b["cross_rmse_cm"],
                              r["fraction_in_corridor"]-b["fraction_in_corridor"]])
        ax.set(title=case.replace("_"," ").capitalize(),xlabel="Completion time (s)")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Vertical tracking RMSE (cm)")
    axes[1].legend(frameon=False,fontsize=7,loc="best")
    save(figure,a.output,"speed_accuracy_tradeoff")
    with (a.output/"paired_against_constant.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["route","method","seed","finish_delta_s","vertical_rmse_delta_cm",
                    "lateral_rmse_delta_cm","corridor_fraction_delta"])
        w.writerows(pairs)

    fig,axes=plt.subplots(3,1,figsize=(7.5,6.6),sharex=True,layout="constrained")
    case="curved_near_stop"
    for method,label,color in zip(METHODS,LABELS,COLORS,strict=True):
        seed=min(by[case,method])
        with np.load(a.data/f"{case}-{method}-{seed}"/"trace.npz") as z:
            projection=z["projected"]
            stop=np.flatnonzero(projection[:,0]>=.99*z["planned_s_m"][-1])
            sl=slice(None,int(stop[0])+1 if stop.size else None)
            axes[0].plot(z["planned_s_m"],z["planned_speed_m_s"],color=color,label=label)
            axes[1].plot(projection[sl,0],1000*z["rail_m"][sl],color=color)
            if method=="adaptive_speed_trim":
                axes[1].plot(z["planned_s_m"],1000*z["planned_trim_m"],color=color,ls="--",
                             label="Scheduled trim target")
            axes[2].plot(projection[sl,0],100*projection[sl,2],color=color)
    axes[0].legend(ncol=2,fontsize=8,frameon=False)
    axes[1].legend(frameon=False,fontsize=8)
    axes[1].axhline(70,color=".5",ls=":")
    axes[2].axhline(4,color=".5",ls=":")
    axes[2].axhline(-4,color=".5",ls=":")
    for ax,label in zip(axes,("Planned speed (m/s)","Carriage (mm)","Vertical error (cm)"),strict=True):
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
    axes[-1].set_xlabel(f"Horizontal progress along the reference (m) · seed {seed}")
    save(fig,a.output,"frontier_speed_trim_error")
    total={k:sum(r[k] for r in rows) for k in ("control_wall_s","physics_and_state_wall_s","sensor_wall_s")}
    share=total["physics_and_state_wall_s"]/sum(total.values())
    lines += ["","Timing across the traced loop (sum over trials).", "",
             f"- Controller: {total['control_wall_s']:.1f} s",
             f"- MuJoCo and reading the state: {total['physics_and_state_wall_s']:.1f} s",
             f"- Sensor processing: {total['sensor_wall_s']:.1f} s",
             f"- Physics and state share: {100*share:.1f}%",
             f"- Amdahl ceiling if all physics/state time disappeared: {1/(1-share):.2f}×.",
             "", "These timings come from concurrent CPU trials and exclude setup, metrics and disk I/O."]
    (a.output/"RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines))

if __name__=="__main__":
    main()
