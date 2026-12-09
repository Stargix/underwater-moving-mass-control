# CUDA cruise evaluation

The CUDA launcher runs same-plant, same-route batches for the nominal cruise study. It includes Warp physics, the position sensor and its CPU-compatible seeded noise, the 80 ms position delay, filtered velocity, a 60 ms actuator queue, the relinearized MPC and either the default reference or the scheduled trim variant. The planning stage builds the route on CPU once. Sensors, MPC state, delays, actions and trajectory buffers stay in CUDA through each episode. Projection onto the route, metrics and saving run on CPU after the batch.

```bash
cd ~/projects/rov-mjlab
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/run_cruise_cuda.py \
  --case curved_near_stop --method adaptive_speed_trim --worlds 64 \
  --seed-start 131 --output outputs/my-cuda-run
```

The development cases and methods are declared by `run_cruise_speed_study.py`. Output must be a fresh directory. Each seed has a trace and metrics JSON. The batch summary includes setup, simulation and total wall time, and the projected-gradient residual. A separate solver residual is also saved for each tick. Domain failures abort the batch and are not labeled successful.

The GPU implementation solves each box-constrained QP approximately using 300 accelerated projected gradient iterations by default. Full closed-loop validation has been conducted for `curved_near_stop / adaptive_speed_trim` on the nominal plant. The same 64 seeds were compared to the CPU implementation including the state-dependent velocity filter and command delay. All episodes completed on both backends. Maximum position separation was 0.0171 mm, the maximum applied action difference was 0.000361, and the maximum absolute difference in vertical RMSE was 0.000337 cm. Maximum GPU projected gradient was 0.001735. The prior 16-world cohort also completed on both backends with at most 0.01693 mm position separation.

On this laptop, one 64-world CUDA run took 8.49 s for setup, 12.47 s for the loop and 26.28 s in total including projection and file saving. CPU with 12 workers and cached route planning took 149.65 s in total, about 5.69 times longer. A small GPU test suite ran concurrently during part of the cached CPU timing, so treat that result as indicative rather than an isolated final benchmark. The 16-world comparison took 22.26 s GPU versus 52.85 s CPU without cached planning, about 2.37 times longer. These timings are from separate process launches on the same machine and include saved output but not Python interpreter/import startup. The GPU batch computes the common reference schedule once while the CPU computes it once per worker. No speedup is asserted for the other routes, methods, model variants, or policy training.

Reproduce the paired comparison with separate output directories. A CPU run should use the frozen evaluation source to match the paper reference:

```bash
PYTHONPATH=outputs/paper-option-1/evaluation-source/src OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python scripts/benchmark_cruise_cpu.py --worlds 64 --workers 12 --output outputs/cpu-test
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/run_cruise_cuda.py --worlds 64 --output outputs/gpu-test
.venv/bin/python scripts/compare_cruise_cuda.py outputs/cpu-test outputs/gpu-test outputs/paired-test.json
```

Use a new CPU and GPU output when changing versions or code. Compare route-level metrics and solver residuals before accepting a different controller or experiment as equivalent. The GPU runner currently handles the nominal plant only. The reserved S and helix, changed plants, NMPC, old spatial benchmark and policy training are separate evaluations and need their own integration and validation.
