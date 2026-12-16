"""Time CPU episodes under the same cruise protocol as the CUDA runner."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from time import perf_counter
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"

from run_cruise_speed_study import run

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worlds",type=int,required=True)
    p.add_argument("--workers",type=int,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    begin=perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        jobs=[executor.submit(run,("curved_near_stop","adaptive_speed_trim",seed,args.output))
              for seed in range(131,131+args.worlds)]
        rows=[job.result() for job in jobs]
    elapsed=perf_counter()-begin
    report={"worlds":args.worlds,"workers":args.workers,"total_including_save_s":elapsed,"results":rows}
    (args.output/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(f"{args.worlds} worlds, {args.workers} workers: {elapsed:.2f}s",flush=True)

if __name__=="__main__":
    main()
