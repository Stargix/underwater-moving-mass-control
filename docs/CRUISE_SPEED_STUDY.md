# Cruise speed and trim development study

This study compares schedules along identical horizontal-arclength parameterizations of three existing nominal routes. The three routes cover a straight descent, a curved descent and a near-stop curved descent. The S and helix remain reserved. The trials use the same nonlinear reduced predictor and relinearized MPC, estimator, plant, observation-noise seeds (131–133), and simulated 60 ms command delay. Each schedule starts at its own steady level trim. During startup the controller holds that steady command until measurements become valid.

- Fixed cruise uses 0.18 m/s.
- Envelope constant uses the fastest constant from 0.16–0.23 m/s that passes the sampled planning screens.
- Adaptive speed uses the same candidate speeds and screens plus acceleration and trim-rate bounds on successive nodes. It minimizes elapsed time with a penalty on speed changes.
- Adaptive speed plus trim reuses exactly that clock. It adds a quadratic cost on the predicted rail reference relative to the trim schedule. This uses a local linear approximation of how accumulated rail-rate actions change the reference. The physical plant still enforces its limits. Matched adaptive-speed trials isolate the effect of adding the trim target.

The planner screens use a straight-line steady trim estimate, 6 mm rail reserve, 15 mm/s reference rate, 0.055 m/s² acceleration, a 0.8 common motor cap and a 0.48 rad/s **course-rate** screen. Course-rate includes turning transients from the witnessed route. It differs from steady body yaw rate. The planning model is an approximation; the replayed controller and actual plant determine the observed performance. The fastest admissible constant is a useful baseline under this discrete screen, with no claim of global optimality.

Evaluate horizontal and vertical errors at 301 equally spaced progress samples on the first passage through up to 99% of each route. A finish requires at least 99% progress and being in the 5 cm horizontal / 4 cm vertical corridor. Allow up to 2 s after the scheduled finish, with continuous tangent motion in the preview. Report the achieved finish time rather than the commanded duration alone. The studied paths have no horizontal crossing. The reserved full-turn helix will require ordered phase matching. Any controller changes after these results need a new evaluation cohort.

## Reproduce

```bash
export PYTHONPATH=outputs/paper-option-1/evaluation-source/src
.venv/bin/python scripts/run_cruise_speed_study.py --check-plans
.venv/bin/python scripts/run_cruise_speed_study.py --workers 12 --output outputs/cruise-speed-v1
.venv/bin/python scripts/report_cruise_speed_study.py outputs/cruise-speed-v1 outputs/cruise-speed-figures
```

The launcher skips complete per-trial records. Use a new directory if changing code, parameters, inputs or dependencies.

## Warp decision before the reserved campaign

Use the timing split from this full episode study together with the earlier same-machine GPU diagnostics. A faster simulation step only benefits the fraction of the loop spent there. For the current predictive controller, measure the whole path from observations to solver, actuation, and metrics. The prior short tests showed strong throughput for captured Warp physics but a much smaller closed-loop improvement with SciPy MPC.

If the full loop is controller-bound, keep the common CPU implementation as the oracle. Profile construction of the quadratic problem and the box-constrained solve separately. Compare CPU process batching against a batched predictor and solver with persistent arrays. A GPU implementation needs fixed control shapes and to avoid copying every world's state and commands every tick. Group worlds that share model topology and preserve the same sensor delays, controller semantics and metrics. Verify actual action traces and route-level accuracy, then benchmark full long episodes with output enabled. Reinforcement-learning training and batch inference can use a device-resident policy and may benefit more from Warp than the current CPU solver.
