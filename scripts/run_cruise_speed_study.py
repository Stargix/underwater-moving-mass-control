"""Development comparison of speed scheduling on identical cruise paths."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.optimize import root

from prepare_cruise_benchmark import init_cruise, vehicle
from rov_mjlab.controllers.mpc import MPCController, MPCSettings
from rov_mjlab.controllers.mpc_predictor import ReducedPredictor
from rov_mjlab.scenarios import Command
from rov_mjlab.sensors import Measurements, SensorCfg

SOURCE = Path("outputs/cruise-preparation-v2")
CASES = ("straight_dive", "curved_dive", "curved_near_stop")
METHODS = ("fixed", "envelope_constant", "adaptive_speed", "adaptive_speed_trim")
SEEDS = (131, 132, 133)
SPEEDS = np.linspace(.16, .23, 15)
START_SPEED = .18
TRIM_RESERVE = .006
TRIM_RATE = .015
# Bound path course rate, including the transient turn entry in the witnessed route.
YAW_MAX = .48
ACCEL_MAX = .055
TRIM_WEIGHT = 40.
_SCHEDULE_CACHE = {}

def reference_archive(case):
    if case == "prescribed_helix":
        return Path("outputs/cruise-helix-v1/prescribed_helix.npz")
    return SOURCE / f"{case}.npz"


class PathGeometry:
    def __init__(self, case):
        archive = reference_archive(case)
        with np.load(archive) as data:
            p, v = data["position_m"], data["velocity_m_s"]
        ds = np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1)
        s = np.r_[0., np.cumsum(ds)]
        self.length = s[-1]
        self.spline = CubicHermiteSpline(s,p,v/np.linalg.norm(v[:,:2],axis=1)[:,None])
        self.grid = np.linspace(0.,self.length,301)
        self.nodes = self.spline(self.grid)
        self.segments = np.diff(self.nodes[:,:2],axis=0)
        self.squares = np.sum(self.segments**2,axis=1)

    def project(self, pos, previous=None):
        # Limit the search to a local window for the looping reserved paths.
        start, end = 0, len(self.segments)
        if previous is not None:
            start = max(0, np.searchsorted(self.grid, previous - .15) - 1)
            end = min(end, np.searchsorted(self.grid, previous + .08))
        segments = self.segments[start:end]
        offset = pos[:2]-self.nodes[start:end,:2]
        fraction = np.clip(np.sum(offset*segments,axis=1)/self.squares[start:end],0,1)
        residual = offset-fraction[:,None]*segments
        idx = np.argmin(np.sum(residual**2,axis=1))
        progress = self.grid[start+idx]+fraction[idx]*(self.grid[start+idx+1]-self.grid[start+idx])
        return progress, np.linalg.norm(residual[idx]), pos[2]-self.spline(progress)[2]

def trim_solution(predictor, u, vz):
    def residual(x):
        rail,motor,pitch=x
        state=np.array([0,0,0,u,0,vz,0,pitch,0,0,rail,rail])
        return (predictor.step(state,[motor,motor,0],.02)-state)[[3,5,8]]/.02
    fit=root(residual,[.04,.33,.16])
    if not fit.success or max(abs(fit.fun))>1e-7:
        raise ValueError("No steady trim estimate")
    return fit.x[:2]

def project_trace(geometry, positions, *, ordered=False):
    if not ordered:
        return np.asarray([geometry.project(p) for p in positions])
    progress, rows = 0., []
    for position in positions:
        row = geometry.project(position, progress)
        progress = row[0]
        rows.append(row)
    return np.asarray(rows)


class PlanningFailure(ValueError):
    pass


def course_rate_per_progress(spline, progress):
    tangent = spline(progress, 1)[..., :2]
    acceleration = spline(progress, 2)[..., :2]
    return np.abs(tangent[..., 0]*acceleration[..., 1] -
                  tangent[..., 1]*acceleration[..., 0]) / np.sum(tangent**2, axis=-1)


def schedule(geometry, cfg, smoothing=2., *, dense_course=False, match_boundary=False):
    s=np.linspace(0.,geometry.length,81)
    d=geometry.spline(s,1)
    dd=geometry.spline(s,2)
    curvature=np.abs(d[:,0]*dd[:,1]-d[:,1]*dd[:,0])/np.linalg.norm(d[:,:2],axis=1)**3
    predictor=ReducedPredictor(cfg)
    estimates=np.array([[trim_solution(predictor,u,slope*u) for u in SPEEDS] for slope in d[:,2]])
    rail,motor=estimates[:,:,0],estimates[:,:,1]
    valid=(np.abs(rail)<=cfg.rail_range[1]-TRIM_RESERVE)&(np.abs(motor)<=.8)&(curvature[:,None]*SPEEDS<=YAW_MAX)
    ds=np.diff(s)
    course_edge = np.ones((len(ds), len(SPEEDS), len(SPEEDS)), dtype=bool)
    if dense_course:
        # Bound interpolated course demand on each edge using its maximum speed.
        samples = s[:-1, None] + ds[:, None]*np.linspace(0., 1., 101)
        peak_rate = course_rate_per_progress(geometry.spline, samples).max(axis=1)
        edge_speed = np.maximum(SPEEDS[:, None], SPEEDS[None, :])
        course_edge = peak_rate[:, None, None]*edge_speed <= YAW_MAX
    slew=np.abs(np.diff(rail,axis=0))*SPEEDS/ds[:,None]
    constant_course = np.diagonal(course_edge, axis1=1, axis2=2).all(axis=0)
    constant_indices=np.flatnonzero(valid.all(axis=0)&(slew<=TRIM_RATE).all(axis=0)&constant_course)
    if not constant_indices.size:
        const = None
    else:
        const = SPEEDS[int(constant_indices[-1])]
    if match_boundary and (const is None or smoothing == 2.):
        raise PlanningFailure("Matched boundaries require a feasible constant and the acceleration-change planner")
    # The dynamic program includes the fastest admissible constant as a feasible baseline.
    if smoothing != 2.:
        # Retain two consecutive speeds so the cost can penalize changes in acceleration.
        speed_change = SPEEDS[None, :] - SPEEDS[:, None]
        start = valid[0] & (SPEEDS == const) if match_boundary else valid[0]
        costs = np.where(start, 0., np.inf)
        _, n = rail.shape
        parents = []
        previous_accel = None
        for i, distance in enumerate(ds):
            dt = 2 * distance / (SPEEDS[:, None] + SPEEDS)
            accel = speed_change / dt
            feasible = (np.abs(accel) <= ACCEL_MAX) & (
                np.abs(rail[i, :, None] - rail[i+1]) <= TRIM_RATE * dt
            ) & valid[i+1] & course_edge[i]
            edge_cost = np.where(feasible, dt + 2 * speed_change**2, np.inf)
            if previous_accel is None:
                costs = costs[:, None] + edge_cost
            else:
                change = accel[None, :, :] - previous_accel[:, :, None]
                transitions = costs[:, :, None] + smoothing * change**2
                parents.append(transitions.argmin(axis=0))
                costs = transitions.min(axis=0) + edge_cost
            previous_accel = accel
        if match_boundary:
            costs[:, SPEEDS != const] = np.inf
        if not np.isfinite(costs.min()):
            raise PlanningFailure("No adaptive schedule under the planning margins")
        a,b = np.unravel_index(costs.argmin(), (n,n))
        indices = [b,a]
        for parent in reversed(parents):
            a,b = parent[a,b],a
            indices.append(a)
        ids = np.asarray(indices[::-1])
        return s,const,SPEEDS[ids],rail[np.arange(len(s)),ids]
    cost=np.where(valid[0],0.,np.inf)
    parents=[]
    for i, distance in enumerate(ds):
        dt=distance/((SPEEDS[:,None]+SPEEDS[None,:])/2)
        admissible=(np.abs(SPEEDS[:,None]-SPEEDS[None,:])<=ACCEL_MAX*dt)
        admissible&=(np.abs(rail[i,:,None]-rail[i+1,None,:])<=TRIM_RATE*dt)
        transition=np.where(admissible & course_edge[i],cost[:,None]+dt+smoothing*(SPEEDS[:,None]-SPEEDS[None,:])**2,np.inf)
        parent=transition.argmin(axis=0)
        parents.append(parent)
        cost=np.where(valid[i+1],transition[parent,np.arange(len(SPEEDS))],np.inf)
    take=int(cost.argmin())
    if not np.isfinite(cost[take]):
        raise PlanningFailure("No adaptive schedule under the planning margins")
    indices=[take]
    for p in reversed(parents):
        take=int(p[take])
        indices.append(take)
    ids=np.array(indices[::-1])
    return s,const,SPEEDS[ids],rail[np.arange(len(s)),ids]

class TimedPath:
    def __init__(self, geometry, s, speeds, rail=None):
        self.geometry=geometry
        self.ts=np.r_[0., np.cumsum(np.diff(s)/((speeds[1:]+speeds[:-1])/2))]
        self.duration_s=float(self.ts[-1])
        self.clock=CubicHermiteSpline(self.ts,s,speeds)
        if rail is not None:
            self.trim_curve=PchipInterpolator(self.ts,rail)
        else:
            self.trim_curve=None

    def sample(self,t):
        now=np.clip(t,0,self.duration_s)
        s=self.clock(now)
        p=self.geometry.spline(s)
        v=self.geometry.spline(s,1)*self.clock(now,1)
        return p+v*np.maximum(0,t-self.duration_s),v

    def trim(self,t):
        return self.trim_curve(np.clip(t,0,self.duration_s))

class PreviewMPC(MPCController):
    def __init__(self,cfg,reference):
        super().__init__(cfg,settings=MPCSettings(solver_budget_s=.5,max_iterations=60),
                         predictor=ReducedPredictor(cfg,rail_lag_s=0.))
        self.timed_ref=reference
        self.trim_integral=np.tril(np.ones((self.settings.horizon,self.settings.horizon)))
        self.trim_integral*=self.settings.prediction_dt*cfg.rail_reference_slew_rate

    def _quadratic(self,initial,targets):
        H,g=super()._quadratic(initial,targets)
        if self.timed_ref.trim_curve is not None:
            A=self.trim_integral
            t=self.previous_time+self.settings.prediction_dt*np.arange(1,self.settings.horizon+1)
            delta=initial[11]+A@self.plan[:,2]-self.timed_ref.trim(t)
            H[2::3,2::3]+=TRIM_WEIGHT*(A.T@A)
            g[2::3]+=TRIM_WEIGHT*(A.T@delta)
        return H,g

def run(job, *, plant=None, smoothing=2., ordered=False):
    case,method,seed,output=job
    cfg=vehicle("nominal")
    geometry=PathGeometry(case)
    key = (case, smoothing)
    if key not in _SCHEDULE_CACHE:
        _SCHEDULE_CACHE[key] = schedule(geometry, cfg, smoothing)
    s,constant,adaptive,trim = _SCHEDULE_CACHE[key]
    if method == "envelope_constant" and constant is None:
        raise PlanningFailure("No constant speed under the planning margins")
    speeds=np.full_like(s,START_SPEED if method=="fixed" else constant)
    if method.startswith("adaptive"):
        speeds=adaptive
    ref=TimedPath(geometry,s,speeds,trim if method=="adaptive_speed_trim" else None)
    sim,motor,rail=init_cruise(plant or cfg,speed=float(speeds[0]))
    controller=PreviewMPC(cfg,ref)
    start_cmd=Command(motor,motor,rail)
    pending=deque([start_cmd]*round(.06*cfg.control_hz))
    sensor=Measurements(SensorCfg(position_std_m=.005,position_delay_s=.08,velocity_filter_s=.5),cfg.control_hz,seed)
    states=[sim.state()]
    timings=[]
    commands=[]
    statuses=Counter()
    sim_wall=sensor_wall=0.
    for _ in range(round((ref.duration_s+2)*cfg.control_hz)):
        start=perf_counter()
        obs=sensor.update(states[-1])
        sensor_wall+=perf_counter()-start
        start=perf_counter()
        cmd=controller(obs,ref)
        timings.append(perf_counter()-start)
        status=controller.last_diagnostics["solver_status"]
        statuses[status]+=1
        pending.append(start_cmd if status=="invalid_measurement" else cmd)
        applied=pending.popleft()
        commands.append([applied.left,applied.right,applied.rail_position])
        start=perf_counter()
        sim.step(applied)
        states.append(sim.state())
        sim_wall+=perf_counter()-start
    times=np.asarray([r["time_s"] for r in states])
    truth=np.asarray([r["position_world_m"] for r in states])
    projected=project_trace(geometry, truth, ordered=ordered)
    rail_actual=np.asarray([r["rail_position_m"] for r in states])
    rail_target=np.asarray([r["rail_reference_m"] for r in states])
    # Compute geometric errors through first valid finish; keep failures and overrun.
    finish=np.flatnonzero((projected[:,0]>=.99*geometry.length)&(projected[:,1]<=.05)&(abs(projected[:,2])<=.04))
    last=finish[0]+1 if finish.size else times.size
    t=times[:last]
    scores=projected[:last]
    target=np.asarray([ref.sample(t_)[0] for t_ in times])
    path=output/f"{case}-{method}-{seed}"
    path.mkdir(exist_ok=True)
    np.savez_compressed(path/"trace.npz",times_s=times,position_m=truth,target_m=target,
        projected=projected,rail_m=rail_actual,rail_reference_m=rail_target,commands=np.asarray(commands),
        planned_s_m=s,planned_speed_m_s=speeds,planned_trim_m=trim,planned_time_s=ref.ts)
    metrics=dict(case=case,method=method,seed=seed,planned_duration_s=ref.duration_s,
        actual_finish_s=float(t[-1]) if finish.size else None, min_speed_m_s=float(min(speeds)),
        max_speed_m_s=float(max(speeds)),coverage=float(max(scores[:,0])/geometry.length),
        fraction_in_corridor=float(np.mean((scores[:,1]<=.05)&(np.abs(scores[:,2])<=.04))),
        cross_rmse_cm=float(100*np.sqrt(np.mean(scores[:,1]**2))),
        vertical_rmse_cm=float(100*np.sqrt(np.mean(scores[:,2]**2))),
        cross_peak_cm=float(100*max(scores[:,1])),vertical_peak_cm=float(100*max(abs(scores[:,2]))),
        control_wall_s=sum(timings),physics_and_state_wall_s=sim_wall,sensor_wall_s=sensor_wall,
        control_p95_ms=1000*float(np.percentile(timings,95)),solver_status=dict(statuses))
    temp=path/"metrics.tmp"
    temp.write_text(json.dumps(metrics,indent=2)+"\n")
    temp.replace(path/"metrics.json")
    return metrics

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("outputs/cruise-speed-v1"))
    p.add_argument("--workers",type=int,default=10)
    p.add_argument("--check-plans",action="store_true")
    args=p.parse_args()
    if args.check_plans:
        for case in CASES:
            _,c,a,rail=schedule(PathGeometry(case),vehicle("nominal"))
            print(case,c,np.min(a),np.max(a),np.max(rail),flush=True)
        return
    args.output.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        jobs=[executor.submit(run,(c,m,s,args.output)) for c in CASES for m in METHODS for s in SEEDS
              if not (args.output/f"{c}-{m}-{s}"/"metrics.json").exists()]
        for i,task in enumerate(as_completed(jobs),1):
            row=task.result()
            print(f"{i}/{len(jobs)} {row['case']} {row['method']} {row['seed']}",flush=True)
    rows=[json.loads((args.output/f"{c}-{m}-{s}"/"metrics.json").read_text())
          for c in CASES for m in METHODS for s in SEEDS]
    (args.output/"summary.json").write_text(json.dumps(rows,indent=2)+"\n")

if __name__=="__main__":
    main()
