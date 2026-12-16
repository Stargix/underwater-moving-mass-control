"""Read reference archives and plot the physical preparation campaign."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicHermiteSpline

class CruiseReference:
    """Same sampled geometry for all methods, with position-consistent velocities."""
    def __init__(self, archive):
        self.name = Path(archive).stem
        with np.load(archive) as data:
            self.duration_s = float(data["time_s"][-1])
            prefix = "preview_" if "preview_time_s" in data else ""
            t, position, velocity = (data[prefix + k] for k in
                                     ("time_s", "position_m", "velocity_m_s"))
        if t[0] != 0 or np.any(np.diff(t) <= 0) or t[-1] < self.duration_s:
            raise ValueError("Reference clock must start at zero, increase, and cover the trial")
        self.spline = CubicHermiteSpline(t, position, velocity)

    def preview(self, times):
        t = np.clip(times, 0, self.spline.x[-1])
        return self.spline(t), self.spline(t, nu=1)

    def sample(self, time_s):
        return self.preview(time_s)

    def acceleration(self, time_s):
        return self.spline(np.clip(time_s, 0, self.spline.x[-1]), nu=2)

def save(fig, output, name):
    for ext in ("png", "pdf"):
        fig.savefig(output / f"{name}.{ext}", dpi=190)
    plt.close(fig)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args=p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report=json.loads((args.source/"report.json").read_text())
    rows=report["envelope"]
    fig, axes=plt.subplots(1,2,figsize=(9,3.5),layout="constrained")
    for profile, color in zip(("nominal","slow_rate","soft_servo","short_stroke"),
                              ("#0072B2","#009E73","#9B60A3","#D55E00"),strict=True):
        for sign, style in ((-1,"--"),(1,"-")):
            run=sorted((r for r in rows if r["profile"]==profile and not r["differential"]
                        and np.sign(r["rail_target_m"])==sign and r["steady"]), key=lambda r:r["speed_m_s"])
            axes[0].plot([r["speed_m_s"] for r in run],[100*r["descent_m_s"] for r in run],
                         color=color,ls=style,marker="o",label=profile.replace("_"," ") if sign>0 else None)
    for sign, color, label in ((-1,"#56B4E9","Rail aft"),(0,"#009E73","Rail centered"),(1,"#D55E00","Rail forward")):
        run=[r for r in rows if r["profile"]=="nominal" and r["differential"]
             and np.sign(r["rail_target_m"])==sign and r["steady"]]
        axes[1].scatter([np.degrees(r["yaw_rate_rad_s"]) for r in run],
                        [100*r["descent_m_s"] for r in run],c=color,label=label)
    axes[0].set(xlabel="Horizontal speed (m/s)",ylabel="Vertical rate, down positive (cm/s)",
                title="A  ·  Straight cruise at rail endpoints")
    axes[1].set(xlabel="Sustained yaw rate (°/s)",ylabel="Vertical rate, down positive (cm/s)",
                title="B  ·  Nominal turning samples")
    for ax in axes:
        ax.axhline(0,color=".5",lw=.8)
        ax.legend(frameon=False,fontsize=8)
        ax.grid(alpha=.19)
    save(fig,args.output,"01_cruise_envelope")

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.2), sharex=True, layout="constrained")
    for profile,color in zip(("nominal","slow_rate","soft_servo"),
                             ("#0072B2","#D55E00","#009E73"),strict=True):
        with np.load(args.source / f"actuator_{profile}.npz") as trace:
            time=trace["time_s"]
            joint, target = trace["rail_m"], trace["rail_reference_m"]
            initial=joint[0]
            axes[0].plot(time,1000*(joint-initial),color=color,label=profile.replace("_"," "))
            axes[0].plot(time,1000*(target-initial),color=color,alpha=.5,ls="--")
            axes[1].plot(time,1000*(target-joint),color=color)
    axes[0].set_ylabel("Travel from trim (mm)")
    axes[0].plot([],[],"--",color=".45",label="applied reference")
    axes[0].legend(frameon=False,fontsize=8,ncol=2)
    axes[1].set(xlabel="Time (s)",ylabel="Reference minus joint (mm)")
    for ax in axes:
        ax.grid(alpha=.19)
    save(fig,args.output,"03_rail_response")

    fig=plt.figure(figsize=(11,6.3),layout="constrained")
    fig.get_layout_engine().set(wspace=.16)
    spatial=fig.add_subplot(121,projection="3d")
    plan=fig.add_subplot(222)
    depth=fig.add_subplot(224)
    for mission,color in zip(
        (r for r in report["missions"] if r["partition"]!="stress"),
        ("#777777","#E69F00","#56B4E9","#0072B2","#D55E00","#009E73"),strict=True):
        ref=CruiseReference(args.source/f"{mission['case']}.npz")
        pos,vel=ref.preview(np.linspace(0,ref.duration_s,241))
        pos=pos-pos[0]
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pos,axis=0),axis=1))]
        if not np.all(np.diff(arc)>0):
            raise ValueError("Cruise benchmark requires forward progress")
        label=mission["case"].replace("_"," ")
        spatial.plot(*pos.T,color=color)
        spatial.scatter(*pos[-1],color=color,s=10)
        plan.plot(*pos[:,:2].T,color=color,label=label)
        depth.plot(arc,-100*pos[:,2],color=color)
    spatial.set(xlabel="x (m)",ylabel="y (m)",zlabel="Relative z (m)",
                title="A  ·  MuJoCo replay witnesses\nVertical scale expanded", zticks=[-.2,-.1,0])
    spatial.set_box_aspect((2,1,.6),zoom=.82)
    plan.set(xlabel="x (m)",ylabel="y (m)",title="B  ·  Horizontal geometry")
    plan.legend(loc="best",fontsize=7,frameon=False,ncol=2)
    depth.set(xlabel="Distance along reference (m)",ylabel="Depth change (cm)",title="C  ·  Depth demand")
    depth.invert_yaxis()
    for ax in (plan,depth):
        ax.grid(alpha=.19)
    save(fig,args.output,"02_cruise_paths")

if __name__=="__main__":
    main()
