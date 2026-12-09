"""Compare paired CPU and CUDA cruise trials and write an auditable report."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cpu",type=Path)
    p.add_argument("gpu",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    c=json.loads((a.cpu/"summary.json").read_text())
    g=json.loads((a.gpu/"summary.json").read_text())
    by={(r["case"],r["method"],r["seed"]):r for r in c["results"]}
    pairs=[]
    for r in g["results"]:
        key=(r["case"],r["method"],r["seed"])
        if key not in by:
            raise ValueError(f"No paired CPU trial: {key}")
        other=by[key]
        name="-".join(map(str,key))
        with np.load(a.cpu/name/"trace.npz") as x, np.load(a.gpu/name/"trace.npz") as y:
            if x["position_m"].shape != y["position_m"].shape:
                raise ValueError(f"Different time grids: {key}")
            diff=np.linalg.norm(x["position_m"]-y["position_m"],axis=1)
            actions=np.max(np.abs(x["commands"]-y["commands"]),axis=1)
            pairs.append({"seed":r["seed"],"max_position_m":float(diff.max()),
                          "rms_position_m":float(np.sqrt(np.mean(diff**2))),
                          "max_action_difference":float(actions.max()),
                          "max_solver_residual":r["solver_residual_max"],
                          "vertical_rmse_difference_cm":r["vertical_rmse_cm"]-other["vertical_rmse_cm"],
                          "lateral_rmse_difference_cm":r["cross_rmse_cm"]-other["cross_rmse_cm"],
                          "cpu_finish_s":other["actual_finish_s"],"gpu_finish_s":r["actual_finish_s"],
                          "finish_mismatch":(other["actual_finish_s"] is None)!=(r["actual_finish_s"] is None)})
    result={"worlds":len(pairs),"cpu_workers":c["workers"],"cpu_wall_s":c["total_including_save_s"],
            "gpu_setup_s":g["setup_s"],"gpu_loop_s":g["loop_s"],"gpu_total_s":g["total_including_save_s"],
            "speedup":c["total_including_save_s"]/g["total_including_save_s"],
            "max_position_difference_m":max(x["max_position_m"] for x in pairs),
            "max_action_difference":max(x["max_action_difference"] for x in pairs),
            "max_projected_gradient":max(x["max_solver_residual"] for x in pairs),
            "max_vertical_rmse_delta_cm":max(abs(x["vertical_rmse_difference_cm"]) for x in pairs),
            "max_lateral_rmse_delta_cm":max(abs(x["lateral_rmse_difference_cm"]) for x in pairs),
            "finish_mismatches":sum(x["finish_mismatch"] for x in pairs),
            "pairs":pairs}
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="pairs"},indent=2))

if __name__=="__main__":
    main()
