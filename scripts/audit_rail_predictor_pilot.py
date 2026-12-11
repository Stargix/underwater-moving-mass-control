"""Audit corrected pilot pairs and recorded causal carriage reconstruction."""
from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np

BASE = Path("outputs/rail-predictor-pilot")
CORRECTED = Path("outputs/rail-adaptive-recheck-v1")
OUT = Path("outputs/rail-pilot-audit-v1")


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fixed = [r for r in csv_rows(BASE/"trials.csv") if r["method"] != "adaptive"]
    adaptive = csv_rows(CORRECTED/"trials.csv")
    rows = fixed + adaptive
    assert len(fixed) == 36 and len(adaptive) == 12
    trials = {(r["plant"],r["case"],r["seed"],r["method"]):r for r in rows}
    assert len(trials) == 48
    pairs=[]
    for plant, case, seed in sorted({key[:3] for key in trials}):
        for first, second in (("generic","zero"),("calibrated","generic"),("adaptive","calibrated")):
            a,b = trials[(plant,case,seed,first)],trials[(plant,case,seed,second)]
            x,y = a["vertical_peak_cm"],b["vertical_peak_cm"]
            pairs.append(dict(plant=plant,case=case,seed=seed,contrast=first+"-"+second,
                              delta_cm=float(x)-float(y) if x and y else None))
    assert len(pairs)==36
    with (OUT/"paired.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(pairs[0]));writer.writeheader();writer.writerows(pairs)
    diagnostics=[]
    for summary in sorted(CORRECTED.glob("*/*/*/*/summary.json")):
        method,plant,case,seed=summary.relative_to(CORRECTED).parts[:4]
        result=json.loads(summary.read_text())[0]
        folder=next((summary.parent/case).glob("plant_*/*/*"))
        def read(name):
            with (folder/(name+".jsonl")).open() as f:
                return [json.loads(line) for line in f]
        log,actions=read("controller"),read("actions")
        differences=[abs(c["reconstructed_rail_reference_m"]-a["rail_reference_after_step_m"])
                     for c,a in zip(log,actions,strict=True)
                     if "reconstructed_rail_reference_m" in c and "rail_reference_after_step_m" in a]
        counts=Counter(c.get("rail_adaptation_status") for c in log)
        tau=np.array([c["rail_tau_s"] for c in log if "rail_tau_s" in c])
        diagnostics.append(dict(plant=plant,case=case,seed=seed,completed=result["metrics"]["completed"],
                                max_reference_gap_m=max(differences),updates=counts["updated"],
                                near_stop=counts["near_stop"],tau_min_s=float(tau.min()),
                                tau_max_s=float(tau.max()),upper_bound_fraction=float(np.mean(tau>.999))))
    with (OUT/"adaptive_diagnostics.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(diagnostics[0]));writer.writeheader();writer.writerows(diagnostics)
    print("48 trials, 36 paired contrasts, 12 corrected adaptive diagnostics")
    for plant in sorted({r["plant"] for r in rows}):
        for contrast in ("generic-zero","calibrated-generic","adaptive-calibrated"):
            x=[p["delta_cm"] for p in pairs if p["plant"]==plant and p["case"]=="combined" and p["contrast"]==contrast]
            print(plant,contrast,"combined",np.round(x,3).tolist(),"mean",round(float(np.mean(x)),3))
    print("maximum reconstructed reference error",max(d["max_reference_gap_m"] for d in diagnostics))

if __name__=="__main__":
    main()
