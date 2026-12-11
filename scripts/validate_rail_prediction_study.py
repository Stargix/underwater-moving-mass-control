"""Evaluate carriage prediction on independent simulated command sequences."""
from collections import deque
import csv
import json
from pathlib import Path
import numpy as np
from rov_mjlab.params import load_config
from rov_mjlab.scenarios import Command
from rov_mjlab.sim.cpu_backend import CpuROV

OUT=Path("outputs/rail-prediction-validation-v1")
PLANTS={"nominal":"configs/thibault_rov_provisional.yaml",
        "soft":"configs/charlie_sensitivity_servo_only.yaml"}
SEQUENCES={
    "step":([(1,0),(3,.035),(2,0)],0.),
    "reversal":([(3,-.03),(3,.03),(2,-.01)],0.),
    "forward":([(2,.025),(3,-.025),(2,0)],.15),
    "near_stops":([(5,.07),(6,-.07),(4,0)],.0),
}


def rollout(cfg, sequence, motor):
    sim=CpuROV(cfg)
    rows=[]
    for duration,target in sequence:
        for _ in range(round(duration*cfg.control_hz)):
            before=sim.state()
            sim.step(Command(motor,motor,target))
            after=sim.state()
            rows.append((before["rail_position_m"],after["rail_position_m"],
                         before["rail_reference_m"],after["rail_reference_m"]))
    return np.array(rows)


def evaluate(data,dt,limits):
    samples=deque(maxlen=100)
    tau=.1751145493
    errors={k:[] for k in ("zero","generic","calibrated","adaptive")}
    taus=[]
    counts={"updated":0,"near_stop":0,"insufficient_excitation":0}
    for current,nxt,ref_before,ref_after in data:
        # Average reference approximates intra-tick ramp input.
        reference=(ref_before+ref_after)/2
        x=reference-current
        taus.append(tau)
        for method,value in (("zero",0),("generic",.25),("calibrated",.1751145493),("adaptive",tau)):
            alpha=-np.expm1(-dt/value) if value else 1.
            errors[method].append(current+alpha*x-nxt)
        low,high=limits
        if current<=low+.002 or current>=high-.002:
            samples.clear()
            counts["near_stop"]+=1
        elif abs(x)<.0005:
            counts["insufficient_excitation"]+=1
        else:
            samples.append((x,nxt-current))
            if len(samples)>=20:
                arr=np.asarray(samples)
                energy=arr[:,0]@arr[:,0]
                if energy>1e-5:
                    alpha=np.clip(arr[:,0]@arr[:,1]/energy,
                                  1-np.exp(-dt/1.),1-np.exp(-dt/.05))
                    tau=float(-dt/np.log1p(-alpha))
                    counts["updated"]+=1
    return {k:float(np.sqrt(np.mean(np.square(v)))*1000) for k,v in errors.items()},taus,counts


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    rows=[]
    for plant,path in PLANTS.items():
        cfg=load_config(path)
        for name,(sequence,motor) in SEQUENCES.items():
            data=rollout(cfg,sequence,motor)
            rmse,taus,counts=evaluate(data,1/cfg.control_hz,cfg.rail_range)
            np.savez_compressed(OUT/f"{plant}_{name}.npz",measurements=data,tau_s=taus)
            rows.append({"plant":plant,"sequence":name,**{k+"_rmse_mm":v for k,v in rmse.items()},
                         "tau_min_s":min(taus),"tau_max_s":max(taus),**counts})
            print(plant,name,rmse,flush=True)
    with (OUT/"prediction.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (OUT/"protocol.json").write_text(json.dumps({"dt_s":.02,"sequences":SEQUENCES,
        "metric":"one-step prediction error initialized from measured position, mm",
        "adaptive":"offline causal replay using measured applied reference; average of tick endpoints",
        "limitations":"noise-free simulation; logged endpoint average approximation; distinct from multi-step MPC forecasts"},indent=2))


if __name__=="__main__":
    main()
