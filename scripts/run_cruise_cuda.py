"""Batched CUDA cruise evaluation using Warp physics and the captured MPC."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
from time import perf_counter

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"

import numpy as np
import torch
import warp as wp

from prepare_cruise_benchmark import init_cruise, vehicle
from run_cruise_speed_study import CASES, METHODS, PathGeometry, PlanningFailure, TimedPath, project_trace, schedule, START_SPEED
from rov_mjlab.controllers.cuda_mpc import CapturedMPC
from rov_mjlab.sim.cuda_cruise_sensors import CruisePositionSensor
from rov_mjlab.sim.mjlab_backend import MjWarpROV


def run(case,method,seeds,output,iterations, *, plant=None, smoothing=2., ordered=False, reference=None):
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    if case not in (*CASES, "s_dive", "prescribed_helix") or method not in METHODS or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Unknown case/method or duplicate/empty seeds")
    if iterations < 1:
        raise ValueError("iterations must be positive")
    begin=perf_counter()
    cfg=vehicle("nominal")
    if reference is None:
        geometry=PathGeometry(case)
        s,constant,adaptive,trim=schedule(geometry,cfg,smoothing)
        if method == "envelope_constant" and constant is None:
            raise PlanningFailure("No constant speed under the planning margins")
        speeds=np.full_like(s,START_SPEED if method=="fixed" else constant)
        if method.startswith("adaptive"):
            speeds=adaptive
        ref=TimedPath(geometry,s,speeds,trim if method=="adaptive_speed_trim" else None)
    else:
        ref = reference
        geometry = ref.geometry
        s = ref.clock(ref.ts)
        speeds = ref.clock(ref.ts, 1)
        trim = ref.trim(ref.ts) if ref.trim_curve is not None else np.zeros_like(s)
    ticks=round((ref.duration_s+2)*cfg.control_hz)
    target=np.zeros((ticks,10,10))
    trim_targets=np.zeros((ticks,10))
    for tick in range(ticks):
        future=tick/cfg.control_hz+.2+np.arange(10)*.2
        for j,time in enumerate(future):
            p,v=ref.sample(time)
            target[tick,j,:3]=p
            target[tick,j,3:6]=v
            target[tick,j,6]=np.arctan2(v[1],v[0])
        if ref.trim_curve is not None:
            trim_targets[tick]=ref.trim(future)
    target=torch.as_tensor(target,device="cuda",dtype=torch.float64)
    trim_targets=torch.as_tensor(trim_targets,device="cuda",dtype=torch.float64)
    plant = plant or cfg
    cpu,motor,rail=init_cruise(plant,speed=float(speeds[0]))
    qpos0,qvel0=cpu.data.qpos.copy(),cpu.data.qvel.copy()
    batch=len(seeds)
    sim=MjWarpROV(plant,num_envs=batch)
    sim.reset(qpos=qpos0,qvel=qvel0)
    controller=CapturedMPC(cfg,batch,iterations=iterations,trim=ref.trim_curve is not None)
    sensor=CruisePositionSensor(seeds,ticks+1)
    plan=torch.zeros((batch,10,3),device="cuda",dtype=torch.float64)
    previous=torch.zeros((batch,3),device="cuda",dtype=torch.float64)
    rail_ref=torch.full((batch,),rail,device="cuda",dtype=torch.float64)
    start=torch.tensor([motor,motor,rail],device="cuda",dtype=torch.float64).repeat(batch,1)
    queue=deque([start.clone() for _ in range(3)])
    pos_history=torch.empty((ticks+1,batch,3),device="cuda",dtype=torch.float32)
    velocity_history=torch.empty_like(pos_history) if reference is not None else None
    rail_history=torch.empty((ticks+1,batch),device="cuda",dtype=torch.float32)
    ref_history=torch.empty_like(rail_history)
    action_history=torch.empty((ticks,batch,3),device="cuda",dtype=torch.float32)
    residual_history=torch.zeros((ticks,batch),device="cuda",dtype=torch.float64)
    errors=torch.zeros(batch,device="cuda",dtype=torch.int32)
    first_failure=torch.full((batch,),ticks+1,device="cuda",dtype=torch.int32)
    # Capture one physics step after warming kernels; restore the initial state.
    sim.step_torch(start.float())
    sim.reset(qpos=qpos0,qvel=qvel0)
    with wp.ScopedCapture(device=sim.device) as capture:
        sim._advance()
    sim.reset(qpos=qpos0,qvel=qvel0)
    graph=capture.graph
    state=sim.torch_state()
    pos_history[0].copy_(state["qpos"][:,:3])
    if velocity_history is not None:
        velocity_history[0].copy_(state["qvel"][:,:3])
    rail_history[0].copy_(state["qpos"][:,sim.rail_qpos_id])
    ref_history[0].copy_(state["rail_reference"])
    torch.cuda.synchronize()
    setup=perf_counter()-begin
    start_time=perf_counter()
    for tick in range(ticks):
        qpos=state["qpos"].to(torch.float64).nan_to_num(nan=0.,posinf=0.,neginf=0.)
        qvel=state["qvel"].to(torch.float64).nan_to_num(nan=0.,posinf=0.,neginf=0.)
        position,velocity,age,valid=sensor.update(qpos[:,:3])
        if valid:
            w,x,y,z=qpos[:,3],qpos[:,4],qpos[:,5],qpos[:,6]
            yaw=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
            pitch=torch.asin((2*(w*y-z*x)).clamp(-1,1))
            initial=torch.cat((position+age*velocity,velocity,yaw[:,None],pitch[:,None],
                               qvel[:,4:6],qpos[:,sim.rail_qpos_id,None],rail_ref[:,None]),dim=1)
            if tick>6:
                plan=torch.cat((.9*plan[:,:-1]+.1*plan[:,1:],plan[:,-1:]),dim=1)
            plan,residual=controller.step(initial,plan,target[tick].expand(batch,-1,-1),
                         previous,trim_targets[tick].expand(batch,-1) if ref.trim_curve is not None else None)
            residual_history[tick].copy_(residual)
            previous=plan[:,0].clone()
            rail_ref=(rail_ref+previous[:,2]*cfg.rail_reference_slew_rate/cfg.control_hz).clamp(*cfg.rail_range)
            cmd=torch.cat((previous[:,:2],rail_ref[:,None]),dim=1)
        else:
            cmd=start
        queue.append(cmd)
        action=queue.popleft()
        action_history[tick].copy_(action)
        wp.copy(sim.actions,wp.from_torch(action.float().contiguous()))
        wp.capture_launch(graph)
        state=sim.torch_state()
        pos_history[tick+1].copy_(state["qpos"][:,:3])
        if velocity_history is not None:
            velocity_history[tick+1].copy_(state["qvel"][:,:3])
        rail_history[tick+1].copy_(state["qpos"][:,sim.rail_qpos_id])
        ref_history[tick+1].copy_(state["rail_reference"])
        first_failure=torch.where((errors==0)&(state["errors"]!=0),tick+1,first_failure)
        errors=torch.maximum(errors,state["errors"])
    torch.cuda.synchronize()
    elapsed=perf_counter()-start_time
    pos,rails,railrefs,actions,residuals,errors,first_failure=[x.cpu().numpy() for x in
        (pos_history,rail_history,ref_history,action_history,residual_history,errors,first_failure)]
    velocities = velocity_history.cpu().numpy() if velocity_history is not None else None
    output.mkdir(parents=True,exist_ok=False)
    rows=[]
    times=np.arange(ticks+1)/cfg.control_hz
    targets=np.asarray([ref.sample(t)[0] for t in times])
    for i,seed in enumerate(seeds):
        stop=int(first_failure[i])
        projected=project_trace(geometry, pos[:stop,i], ordered=ordered)
        finish=np.flatnonzero((projected[:,0]>=.99*geometry.length)&(projected[:,1]<=.05)&(abs(projected[:,2])<=.04))
        last=finish[0]+1 if finish.size else stop
        score=projected[:last]
        d=output/f"{case}-{method}-{seed}"
        d.mkdir()
        extra = {} if velocities is None else {"velocity_m_s": velocities[:stop,i]}
        np.savez_compressed(d/"trace.npz",times_s=times[:stop],position_m=pos[:stop,i],target_m=targets[:stop],
            projected=projected,rail_m=rails[:stop,i],rail_reference_m=railrefs[:stop,i],commands=actions[:stop-1,i],
            planned_s_m=s,planned_speed_m_s=speeds,planned_trim_m=trim,planned_time_s=ref.ts,
            solver_residual=residuals[:stop-1,i], **extra)
        row=dict(case=case,method=method,seed=seed,
                 actual_finish_s=float(times[finish[0]]) if finish.size else None,
                 simulation_error=int(errors[i]),
                 coverage=float(max(score[:,0])/geometry.length),
                 fraction_in_corridor=float(np.mean((score[:,1]<=.05)&(np.abs(score[:,2])<=.04))),
                 cross_rmse_cm=float(100*np.sqrt(np.mean(score[:,1]**2))),
                 vertical_rmse_cm=float(100*np.sqrt(np.mean(score[:,2]**2))),
                 solver_residual_max=float(np.max(residuals[:stop-1,i], initial=0.)),
                 planned_duration_s=float(ref.duration_s))
        (d/"metrics.json").write_text(json.dumps(row,indent=2)+"\n")
        rows.append(row)
    total=perf_counter()-begin
    report=dict(worlds=batch,ticks=ticks,setup_s=setup,loop_s=elapsed,total_including_save_s=total,
                transitions_per_s=ticks*batch/elapsed,iterations=iterations,results=rows)
    (output/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="results"},indent=2),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case",default="curved_near_stop")
    p.add_argument("--method",default="adaptive_speed_trim")
    p.add_argument("--worlds",type=int,default=16)
    p.add_argument("--seed-start",type=int,default=131)
    p.add_argument("--iterations",type=int,default=300)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.worlds < 1:
        p.error("worlds must be positive")
    run(a.case,a.method,list(range(a.seed_start,a.seed_start+a.worlds)),a.output,a.iterations)
