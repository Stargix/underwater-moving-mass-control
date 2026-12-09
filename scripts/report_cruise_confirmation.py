"""Gate CPU/CUDA parity and summarize a completed reserved campaign."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

KEYS = ("case", "plant", "method", "seed")
BASELINE = "envelope_constant"


def read(output):
    manifest = json.loads((output/"manifest.json").read_text())
    expected = {(r,p,m,s) for r in manifest["cases"] for p in manifest["actual_plant"]
                for m in manifest["methods"] for s in manifest["seeds"]}
    rows = json.loads((output/"summary.json").read_text())
    index = {tuple(row[k] for k in KEYS): row for row in rows}
    if set(index) != expected or len(rows)!=len(index):
        raise ValueError("Missing, duplicate or unexpected episodes")
    return manifest, index


def compare(cpu, gpu):
    a, oracle = read(cpu)
    b, candidate = read(gpu)
    for key in ("mode", "cases", "methods", "seeds", "actual_plant", "nominal_planner_and_mpc",
                "paths_sha256", "tools_sha256", "smoothing"):
        if a[key] != b[key]:
            raise ValueError(f"Conflicting manifests: {key}")
    if (a["backend"],b["backend"]) != ("cpu","cuda") or a["mode"]!="parity":
        raise ValueError("Pass the CPU and CUDA parity cohorts in that order")
    result=[]
    for key,ref in sorted(oracle.items()):
        row=candidate[key]
        pair={**dict(zip(KEYS,key,strict=True)), "cpu_status":ref["status"], "gpu_status":row["status"]}
        comparable=bool(ref.get("trace") and row.get("trace"))
        ok=comparable and ref["status"]==row["status"] and row["status"] in ("complete","tracking_failure")
        if comparable:
            with np.load(cpu/ref["trace"]) as x, np.load(gpu/row["trace"]) as y:
                if x["times_s"].shape!=y["times_s"].shape or not np.allclose(x["times_s"],y["times_s"],atol=1e-9,rtol=0):
                    raise ValueError(f"Different time grids: {key}")
                np.testing.assert_allclose(x["target_m"],y["target_m"],atol=1e-8,rtol=0)
                pair["peak_position_delta_m"]=float(np.linalg.norm(x["position_m"]-y["position_m"],axis=1).max())
                actions=np.abs(x["commands"]-y["commands"])
                pair["peak_motor_delta"]=float(actions[:,:2].max())
                pair["peak_rail_reference_delta_m"]=float(actions[:,2].max())
            finish=abs(ref["actual_finish_s"]-row["actual_finish_s"]) if ref["status"]==row["status"]=="complete" else None
            vertical=abs(ref["vertical_rmse_cm"]-row["vertical_rmse_cm"])
            lateral=abs(ref["cross_rmse_cm"]-row["cross_rmse_cm"])
            residual=row["solver_residual_max"]
            pair.update(finish_delta_s=finish,vertical_rmse_delta_cm=vertical,
                        lateral_rmse_delta_cm=lateral,projected_gradient_max=residual,
                        coverage_delta=abs(ref["coverage"]-row["coverage"]))
            ok = (ok and pair["peak_position_delta_m"]<=.002 and max(vertical,lateral)<=.02
                  and (finish is None or finish<=.06) and residual<=.01 and pair["coverage_delta"]<=.01)
        result.append({**pair,"pass":bool(ok)})
    return {"pass":all(r["pass"] for r in result),"pairs":result}


def describe(output):
    manifest, rows=read(output)
    if manifest["mode"]!="confirm":
        raise ValueError("Report requires a confirm cohort")
    lines=["# Held-out cruise evaluation","",
           "RMSE is sampled at equal horizontal progress. Missing metrics are reported via the coverage and status counts.",
           "", "| Route | Plant | Method | Completed / total | Planning failures | Tracking failures | Simulation failures | Mean coverage | In corridor † | Paired time delta vs constant (s) | Paired n | Vertical RMSE (cm) | Lateral RMSE (cm) | Max GPU residual |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(values, places=2):
        return f"{mean(values):.{places}f}" if values else "—"
    for c in manifest["cases"]:
        for p in manifest["actual_plant"]:
            for m in manifest["methods"]:
                group = [rows[c,p,m,s] for s in manifest["seeds"]]
                base = [rows[c,p,BASELINE,s] for s in manifest["seeds"]]
                outcomes=Counter(r["status"] for r in group)
                times=[r["actual_finish_s"]-b["actual_finish_s"] for r,b in zip(group,base,strict=True)
                       if r["status"]==b["status"]=="complete"]
                coverage=fmt([100*r.get("coverage",0.) for r in group],1)
                z=fmt([r["vertical_rmse_cm"] for r in group if "vertical_rmse_cm" in r])
                xy=fmt([r["cross_rmse_cm"] for r in group if "cross_rmse_cm" in r])
                corridor=fmt([100*r["fraction_in_corridor"] for r in group if "fraction_in_corridor" in r],1)
                residual=max((r["solver_residual_max"] for r in group if "solver_residual_max" in r),default=None)
                residual_text="—" if residual is None else f"{residual:.4g}"
                lines.append(f"| {c} | {p} | {m} | {outcomes['complete']}/{len(group)} | {outcomes['planning_failure']} | "
                             f"{outcomes['tracking_failure']} | {outcomes['simulation_failure']} | {coverage}% | "
                             f"{corridor} | {fmt(times)} | {len(times)} | {z} | {xy} | {residual_text} |")
    lines.extend(["", "† Percentage of sampled progress in the corridor, averaged over episodes with traces. Review alongside coverage and statuses."])
    return "\n".join(lines)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu",type=Path)
    p.add_argument("--gpu",type=Path)
    p.add_argument("--runs",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.runs and not (a.cpu or a.gpu):
        a.output.write_text(describe(a.runs),encoding="utf-8")
    elif a.cpu and a.gpu and not a.runs:
        report=compare(a.cpu,a.gpu)
        a.output.write_text(json.dumps(report,indent=2)+"\n")
        print(f"{sum(r['pass'] for r in report['pairs'])}/{len(report['pairs'])} parity pairs passed.")
        if not report["pass"]:
            raise SystemExit(1)
    else:
        p.error("Specify either --runs or both --cpu and --gpu")


if __name__=="__main__":
    main()
