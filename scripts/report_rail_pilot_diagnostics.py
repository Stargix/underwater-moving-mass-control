"""Summarize recorded pilot actuator activity and controller wall times."""
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np
OUT=Path("outputs/rail-diagnostics-v1")


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    rows=[]
    roots=(Path("outputs/rail-predictor-pilot"),Path("outputs/rail-adaptive-recheck-v1"))
    for root in roots:
        for file in sorted(root.glob("*/*/*/*/summary.json")):
            method,plant,case,seed=file.relative_to(root).parts[:4]
            if root==roots[0] and method=="adaptive":
                continue
            data=json.loads(file.read_text())[0]
            m=data["metrics"]
            folder=next((file.parent/case).glob("plant_*/*/*"))
            with np.load(folder/"controller_timing.npz") as timing:
                times=timing["computation_s"]
            with (folder/"controller.jsonl").open() as stream:
                statuses=Counter(json.loads(line).get("solver_status","missing") for line in stream)
            rows.append(dict(method=method,plant=plant,case=case,seed=seed,
                p50_ms=float(np.percentile(times,50)*1000),p95_ms=float(np.percentile(times,95)*1000),
                p99_ms=float(np.percentile(times,99)*1000),max_ms=float(np.max(times)*1000),
                misses=int(np.sum(times>.02)),solver_statuses=json.dumps(statuses,sort_keys=True),
                motor_saturation=m["motor_saturation_fraction"],
                min_yaw_margin_nm=m["minimum_yaw_margin_nm"],rail_limit_fraction=m["rail_limit_fraction"]))
    assert len(rows)==48
    with (OUT/"diagnostics.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    for method in sorted({r["method"] for r in rows}):
        rs=[r for r in rows if r["method"]==method]
        print(method,"p95 range ms",round(min(x["p95_ms"] for x in rs),2),
              round(max(x["p95_ms"] for x in rs),2),"deadline misses",sum(x["misses"] for x in rs),
              "max motor saturation",max(x["motor_saturation"] for x in rs),
              "min yaw margin",round(min(x["min_yaw_margin_nm"] for x in rs),3),flush=True)
    (OUT/"protocol.json").write_text(json.dumps({"timing":"full controller call, parallel pilot, simulated command latency fixed at 20 ms","deadline_s":.02,"yaw_margin":"legacy minimum across complete episode; not demand-direction attribution","solver_wall_time":"not separately instrumented","sample_count":len(rows)},indent=2))


if __name__=="__main__":
    main()
