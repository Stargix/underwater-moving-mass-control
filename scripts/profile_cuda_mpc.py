"""Profile batched MPC quadratic and projected box solver against the CPU implementation."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from scipy.optimize import minimize
from rov_mjlab.controllers.cuda_mpc import quadratic_batch, solve_box_qp
from rov_mjlab.controllers.mpc import MPCController
from rov_mjlab.params import load_config

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds",type=int,default=16)
    parser.add_argument("--repeats",type=int,default=5)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists() or min(args.worlds,args.repeats)<1:
        parser.error("Use a fresh output and positive counts")
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    cfg=load_config("configs/thibault_rov_provisional.yaml")
    rng=np.random.default_rng(725)
    initial=rng.normal(0,.02,(args.worlds,12))
    initial[:,10:12]=rng.uniform(-.03,.03,(args.worlds,2))
    plan=rng.uniform(-.5,.5,(args.worlds,10,3))
    targets=rng.normal(0,.02,(args.worlds,10,10))
    previous=rng.uniform(-.3,.3,(args.worlds,3))
    controllers=[MPCController(cfg) for _ in range(args.worlds)]
    def cpu():
        models=[]
        for i,c in enumerate(controllers):
            c.plan=plan[i].copy()
            c.previous_action=previous[i]
            H,g=c._quadratic(initial[i],targets[i])
            a=minimize(lambda x:(.5*x@H@x+g@x,H@x+g),np.zeros(30),jac=True,
                       method="L-BFGS-B",bounds=list(zip(-1-c.plan.ravel(),1-c.plan.ravel(),strict=True)),
                       options={"maxiter":1000,"gtol":1e-10,"ftol":1e-14})
            models.append((H,g,a.x))
        return models
    x=[torch.tensor(v,dtype=torch.float64,device="cuda") for v in (initial,plan,targets,previous)]
    def gpu():
        H,g,clipped=quadratic_batch(x[0],x[1],x[2],cfg,x[3],lag=.25)
        correction,residual=solve_box_qp(H,g,clipped.reshape(args.worlds,-1),iterations=300)
        return H,g,correction,residual
    gpu()
    torch.cuda.synchronize()
    start=perf_counter()
    for _ in range(args.repeats):
        ref=cpu()
    cpu_time=(perf_counter()-start)/args.repeats
    start=perf_counter()
    for _ in range(args.repeats):
        H,g,c,residual=gpu()
    torch.cuda.synchronize()
    gpu_time=(perf_counter()-start)/args.repeats
    graph_error=None
    graph_time=None
    try:
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gpu_outputs=gpu()
        torch.cuda.synchronize()
        start=perf_counter()
        for _ in range(args.repeats):
            graph.replay()
        torch.cuda.synchronize()
        graph_time=(perf_counter()-start)/args.repeats
        H,g,c,residual=gpu_outputs
    except RuntimeError as exc:
        graph_error=str(exc)
    H,g,c,residual=[v.cpu().numpy() for v in (H,g,c,residual)]
    hc,gc,xc=[np.array([r[i] for r in ref]) for i in range(3)]
    result={"worlds":args.worlds,"repeats":args.repeats,
            "cpu_serial_s_per_batch":cpu_time,"gpu_s_per_batch":gpu_time,
            "cpu_serial_to_gpu_ratio":cpu_time/gpu_time,
            "gpu_graph_s_per_batch":graph_time,"gpu_graph_error":graph_error,
            "hessian_max_abs_difference":float(np.max(abs(hc-H))),
            "gradient_max_abs_difference":float(np.max(abs(gc-g))),
            "action_max_abs_difference":float(np.max(abs(xc-c))),
            "gpu_max_projected_gradient":float(max(residual)),
            "note":"Quadratic and solver only, warmed GPU. Excludes physics, sensor processing and transfers. CPU is serial and solved to strict tolerance."}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
