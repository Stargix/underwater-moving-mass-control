"""Prescribe a helix independently and record a bounded MuJoCo replay witness."""
import argparse
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicHermiteSpline

from prepare_cruise_benchmark import TOL, init_cruise, rollout, vehicle
from rov_mjlab.controllers.mpc import offline_slew_mpc
from rov_mjlab.sim.cpu_backend import CpuROV

SPEED = .18
RADIUS = .78
DESCENT = .008
BLEND = 4.
APPROACH = 3.
EXIT = 5.

class Helix:
    """Constant speed with smooth entry into and out of a one-turn helix."""
    def __init__(self, origin, hz):
        self.start = APPROACH + BLEND
        self.end = self.start + 2*np.pi*RADIUS/SPEED
        self.duration_s = np.ceil((self.end+BLEND+EXIT)*hz)/hz
        t = np.linspace(0., self.duration_s+3., int(round((self.duration_s+3)*hz*4))+1)
        def transition(start):
            u=np.clip((t-start)/BLEND,0,1)
            return u**3*(10-15*u+6*u*u)
        active=transition(APPROACH)-transition(self.end)
        yaw=cumulative_trapezoid(SPEED/RADIUS*active,t,initial=0)
        v=np.c_[SPEED*np.cos(yaw),SPEED*np.sin(yaw),-DESCENT*active]
        pos=np.asarray(origin)+cumulative_trapezoid(v,t,axis=0,initial=0)
        self.spline=CubicHermiteSpline(t,pos,v)
        p, v = self.sample(self.start)
        normal = np.array([-v[1],v[0]])/SPEED
        self.center=p[:2]+RADIUS*normal

    def sample(self,t):
        t=np.clip(t,0,self.spline.x[-1])
        return self.spline(t),self.spline(t,1)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/cruise-helix-v1"))
    args=parser.parse_args()
    out=args.output
    out.mkdir(parents=True, exist_ok=False)
    cfg=vehicle("nominal")
    sim,_,_=init_cruise(cfg, speed=SPEED)
    qpos,qvel=sim.data.qpos.copy(),sim.data.qvel.copy()
    ref=Helix(sim.position,cfg.control_hz)
    controller=offline_slew_mpc(cfg)
    commands=[]
    statuses={}
    for _ in range(round(ref.duration_s*cfg.control_hz)):
        obs=sim.state()
        # Perfect state is used only to find a feasible command sequence.
        quat=obs["quaternion_wxyz"]
        from scipy.spatial.transform import Rotation
        rot=Rotation.from_quat(quat,scalar_first=True)
        obs["angular_velocity_body_rad_s"]=rot.inv().apply(obs["angular_velocity_world_rad_s"])
        obs.update(position_age_s=0.,attitude_age_s=0.,encoder_age_s=0.)
        cmd=controller(obs,ref)
        status=controller.last_diagnostics["solver_status"]
        statuses[status]=statuses.get(status,0)+1
        commands.append((cmd.left,cmd.right,cmd.rail_position))
        sim.step(cmd)
    replay=CpuROV(cfg)
    replay.reset(qpos=qpos,qvel=qvel)
    data=rollout(replay,np.asarray(commands))
    t=data["time_s"]
    target, vel=ref.sample(t)
    errors=data["position_m"]-target
    tangent=vel[:,:2]/SPEED
    along=np.sum(errors[:,:2]*tangent,axis=1)
    lateral=np.sum(errors[:,:2]*np.c_[-tangent[:,1],tangent[:,0]],axis=1)
    core=(t>=ref.start)&(t<=ref.end)
    # Compare equal phase markers. The recorded core can lag the target slightly.
    radial=np.linalg.norm(data["position_m"][:,:2]-ref.center,axis=1)-RADIUS
    angle=np.unwrap(np.arctan2(*(data["position_m"][:,:2]-ref.center)[:,::-1].T))
    result={
        "case":"prescribed_helix","partition":"reserved","radius_m":RADIUS,
        "horizontal_speed_m_s":SPEED,"steady_descent_m_s":DESCENT,
        "descent_per_turn_m":2*np.pi*RADIUS/SPEED*DESCENT,
        "core_s":[ref.start,ref.end],"duration_s":ref.duration_s,
        "full_trace_peak_cross_m":float(max(abs(lateral))),
        "full_trace_peak_vertical_m":float(max(abs(errors[:,2]))),
        "full_trace_peak_along_m":float(max(abs(along))),
        "core_peak_radius_error_m":float(max(abs(radial[core]))),
        "core_phase_turns":float(np.ptp(angle[core])/(2*np.pi)),
        "rail_reference_margin_m":float(min(cfg.rail_range[1]-max(data["rail_reference_m"]),min(data["rail_reference_m"])-cfg.rail_range[0])),
        "peak_motor_command":float(np.max(np.abs(data["commands"][:,:2]))),
        "planning_solver_status":statuses,
    }
    result["passes"]=bool(result["full_trace_peak_cross_m"]<=TOL["transverse_m"]
                          and result["full_trace_peak_vertical_m"]<=TOL["vertical_m"]
                          and result["full_trace_peak_along_m"]<=.10
                          and result["core_phase_turns"]>=.98)
    extended_t=np.arange(round((ref.duration_s+2.5)*cfg.control_hz)+1)/cfg.control_hz
    p,v=ref.sample(extended_t)
    np.savez_compressed(out/"prescribed_helix.npz",time_s=t,position_m=target,
                        velocity_m_s=vel,preview_time_s=extended_t,preview_position_m=p,
                        preview_velocity_m_s=v,qpos0=qpos,qvel0=qvel)
    np.savez_compressed(out/"helix_replay.npz",**data)
    (out/"report.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)

    fig=plt.figure(figsize=(10,5),layout="constrained")
    plan=fig.add_subplot(121,projection="3d")
    error=fig.add_subplot(222)
    rail=fig.add_subplot(224,sharex=error)
    for positions, label, color, style in ((target,"Prescribed","#333333","--"),
                                           (data["position_m"],"Replay","#0072B2","-")):
        relative=positions-target[0]
        plan.plot(*relative.T,color=color,ls=style,label=label)
    plan.set(xlabel="x (m)",ylabel="y (m)",zlabel="Relative z (m)",title="Prescribed helix in MuJoCo")
    plan.set_box_aspect((1.4,1,.5),zoom=.83)
    plan.legend(frameon=False)
    error.plot(t,100*lateral,label="Cross-track")
    error.plot(t,100*errors[:,2],label="Vertical")
    error.plot(t,100*along,label="Along-track",alpha=.8)
    error.legend(ncol=3,fontsize=8,frameon=False)
    error.set(ylabel="Signed error (cm)")
    rail.plot(t,1000*data["rail_reference_m"],ls="--",label="Applied reference")
    rail.plot(t,1000*data["rail_m"],label="Joint position")
    rail.axhline(70,color=".5",ls=":",label="Rail stop")
    rail.set(xlabel="Time (s)",ylabel="Carriage (mm)")
    rail.legend(frameon=False,fontsize=8)
    for ax in (error,rail):
        ax.axvspan(ref.start,ref.end,color=".92",zorder=0)
        ax.grid(alpha=.18)
    for ext in ("png","pdf"):
        fig.savefig(out/f"helix_validation.{ext}",dpi=190)
    plt.close(fig)
    if not result["passes"]:
        raise SystemExit("Witness did not meet fixed thresholds; see recorded errors.")

if __name__=="__main__":
    main()
