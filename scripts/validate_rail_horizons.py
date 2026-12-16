"""Check 0.2 s and 2 s MPC carriage forecasts on reserved input sequences."""
from pathlib import Path
import csv
import numpy as np
from rov_mjlab.params import load_config
from rov_mjlab.controllers.mpc_predictor import ReducedPredictor

ROOT=Path("outputs/rail-prediction-validation-v1")
def main():
    vehicle=load_config("configs/thibault_rov_provisional.yaml")
    predictors={"zero":ReducedPredictor(vehicle,0),
                "generic":ReducedPredictor(vehicle,.25),
                "calibrated":ReducedPredictor(vehicle,.1751145493),
                "adaptive":ReducedPredictor(vehicle,.1751145493)}
    rows=[]
    for path in sorted(ROOT.glob("*.npz")):
        with np.load(path) as f:
            data,tau=f["measurements"],f["tau_s"]
        for horizon in (.2,2.):
            steps=round(horizon/.02)
            for method,predictor in predictors.items():
                errors=[]
                for start in range(0,len(data)-steps,steps):
                    state=np.zeros(12)
                    state[2]=-3.
                    state[10]=data[start,0]
                    state[11]=data[start,2]
                    if method=="adaptive":
                        predictor.rail_lag_s=float(tau[start])
                    for tick in range(start,start+steps,10):
                        delta=data[tick+9,3]-data[tick,2]
                        action=np.array([0.,0.,delta/(.2*vehicle.rail_reference_slew_rate)])
                        state=predictor.step(state,action,.2)
                    errors.append(state[10]-data[start+steps-1,1])
                rows.append(dict(sequence=path.stem,horizon_s=horizon,method=method,
                                 count=len(errors),rmse_mm=float(1000*np.sqrt(np.mean(np.square(errors))))))
    with (ROOT/"horizon_rmse.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for r in rows:
        if r["sequence"] in ("nominal_reversal","soft_reversal"):
            print(r,flush=True)


if __name__=="__main__":
    main()
