# Rail predictor: pilot mechanism and deadline diagnostics

These are exploratory development results, not a confirmatory comparison or a proof of a new physical mechanism. Reserved seeds 401–410 were not used.

## Matched pilot traces

`scripts/rail_deep_diagnostics.py` reads the pre-existing combined-maneuver runs for both plants, seeds 301 and 302. It compares the three fixed predictors and the corrected adaptive rerun. It writes phase summaries and a diagnostic figure; dashed rail curves are requested references and solid curves are measured rail positions. The 40–48 s interval contains the turn and the start of the depth reversal. The 24–26 and 40–42 s windows describe the initial responses and must not be confused with the whole-episode maximum.

On the degraded servo, seed 301 in the 40–48 s window, the maximum absolute vertical errors are 2.28 cm (zero), 2.52 cm (calibrated) and 3.07 cm (adaptive). With seed 302 they are 2.16, 2.39 and 3.05 cm. These are small paired samples, with tuning and horizon held fixed. Similar mean total thrust across the three controllers in this interval does not establish that one MPC commands more aggressive initial thrust. The trajectories and the carriage have different phase histories, but the observations alone do not prove phase-lead compensation or its cause. The earlier prediction accuracy result and this trajectory result use different experiments; neither implies causality.

## Adaptive upper bound

The estimator fits a bounded first-order model on up to 100 excited samples, clears its window near stops and caps tau at 1 s. For each combined pilot, the diagnostic reconstructs intra-tick slew and the rolling unbounded fit at each new cap arrival. In these four runs it arrives at the cap twice per run, once around 0.64–0.70 s and once around 61.7–63.2 s. At the first arrivals 15–18 of 20 samples show motion opposite the reconstructed instantaneous reference error and the raw fitted coefficient is negative; at later arrivals 39–46 of 100 samples have opposite signs and the fitted coefficient is below the 0.0198 lower bound. This explains mathematically why clipping reaches the tau bound. It does not isolate why the signs arise: inertia, limited excitation, closed-loop variation, slew approximation or estimator mismatch require controlled interventions. Encoder noise was zero. The 1 s cap is a parameter constraint, not a measured physical constant.

## Deadline experiment

`scripts/rail_deadline_study.py` runs the 64 s combined case serially at 50 Hz, seed 301, nominal and soft plants, zero/generic/calibrated controllers, with either the original fixed 60 ms command delay or the same delay plus a 20 ms wall-clock acceptance deadline. When late, the latter enqueues the last accepted command; it does not discard the controller's internal updated state. The controller has a 500 ms solver budget; thus this experiment tests output dropping and hold, not an early-terminated 20 ms optimizer.

In `outputs/rail-deadline-study-v1`, all 12 runs completed and the six deadline runs dropped 33–53 of 3,200 commands. Maximum absolute vertical error changed by 0 to +0.0143 cm versus the corresponding no-hold run. This is an exploratory one-seed comparison: timing events differ across the two runs with process scheduling and machine load. It is not a common injected delay schedule, a performance guarantee, or proof of real-time safety. The runner blocks while it computes; it does not simulate overlapping jobs, multiple missed periods or a real scheduler. The controller's internal state continues to evolve on rejected actions. Modeling those details and testing an actual real-time platform would require additional work.

The initial 12-run instrumentation includes finite-value checking in the solver timing. The later precise pair has the solver call timed separately in `outputs/rail-deadline-precise-v1`. Both separately record construction time and full controller time. The precise soft-servo calibrated pair dropped 46 commands; its vertical maximum changed from 4.3152 to 4.3181 cm. Its controller, problem construction, and solver p95 values with deadline hold were 15.13, 11.00, and 3.97 ms, respectively. The 19 tests in `tests/test_rail_deadline.py`, `tests/test_experiments.py`, `tests/test_mpc.py` and `tests/test_adaptive_rail.py` passed. These tests do not certify physical fidelity.

## Reproduction

Run from the checkout with the project's Python environment. Use new output paths to avoid replacing existing evidence:

```bash
PYTHONPATH=src python scripts/rail_deep_diagnostics.py --output outputs/rail-deep-diagnostics-new
PYTHONPATH=src python scripts/rail_deadline_study.py --output outputs/rail-deadline-new
```

For comparable wall-clock timings run the deadline study alone on the same machine with no competing CPU-heavy workloads. Its manifests and trial metadata describe configurations and source hashes. The output directories are local, not guaranteed to be tracked by Git.
