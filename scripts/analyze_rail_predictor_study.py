"""Compute per-trial and paired vertical errors for the rail study."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from plot_spatial_trial import load_reference, load_rows

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    rows=[]
    for summary in sorted(args.root.glob("*/*/*/*/summary.json")):
        method, plant, case, seed = summary.relative_to(args.root).parts[:4]
        report=json.loads(summary.read_text())
        if len(report)!=1:
            raise ValueError(f"Unexpected results in {summary}")
        result=report[0]
        folder=next((summary.parent/case).glob("plant_*/*/*"))
        meta=json.loads((folder/"metadata.json").read_text())
        states=load_rows(folder/"truth.jsonl")
        times=np.array([x["time_s"] for x in states])
        pos=np.array([x["position_world_m"] for x in states])
        target,_=load_reference(meta["reference"]).preview(times)
        mask=(times>= (40 if case=="turn_only" else 24)-1e-8)&(times<= (48 if case=="turn_only" else 56)+1e-8)
        complete=bool(result["metrics"]["completed"])
        errors=pos[mask]-target[mask]
        rows.append({"method":method,"plant":plant,"case":case,"seed":int(seed),
                     "completed":complete,"legacy_pass":result["metrics"]["tracking_success"],
                     "vertical_peak_cm":float(100*np.max(abs(errors[:,2]))) if complete and len(errors) else None,
                     "vertical_rmse_cm":float(100*np.sqrt(np.mean(errors[:,2]**2))) if complete and len(errors) else None,
                     "rmse_3d_cm":float(100*np.sqrt(np.mean(np.sum(errors**2,axis=1)))) if complete and len(errors) else None})
    if not rows:
        raise ValueError("No completed result records")
    with (args.root/"trials.csv").open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    by={(r["plant"],r["case"],r["seed"],r["method"]):r for r in rows}
    pairs=[]
    for plant,case,seed in sorted({(r["plant"],r["case"],r["seed"]) for r in rows}):
        for a,b in (("generic","zero"),("calibrated","generic"),("adaptive","calibrated")):
            first,second=by.get((plant,case,seed,a)),by.get((plant,case,seed,b))
            if first and second:
                x,y=first["vertical_peak_cm"],second["vertical_peak_cm"]
                pairs.append(dict(plant=plant,case=case,seed=seed,contrast=a+"-"+b,
                                  peak_delta_cm=x-y if x is not None and y is not None else None))
    if pairs:
        with (args.root/"paired.csv").open("w",newline="") as stream:
            w=csv.DictWriter(stream,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)
    print(f"Analyzed {len(rows)} trials and {len(pairs)} pairs")

if __name__=="__main__":
    main()
