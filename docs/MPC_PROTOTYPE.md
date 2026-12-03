# Predictive control for the provisional Charlie model

The paired benchmark runs the MPC and cascade on the same MuJoCo CPU plant,
with the same sensors, reference, delays and logged metrics. The MPC uses a
separate predictor with world-frame translation, yaw, pitch, body rates
and carriage position and reference. The predictor includes anisotropic
added inertia and drag, hydrostatics, the configured motor curve, rail travel
and rail reference slew. It approximates the carriage response with a
first-order lag of 0.25 s. The slew-only variant changes just that lag.
Both predictors use the provisional plant parameters. Roll, cable forces,
unmeasured current and actuator transport delays remain outside the predictor.
The runner can apply delays and disturbances on the simulated plant.

The controller relinearizes the predictor along its previous plan at each
update. It solves a box-constrained quadratic problem using SciPy with an
analytic objective gradient. The prediction horizon is 2 s, with 10 steps
at 0.2 s. The runner requests actions at 50 Hz. The first two actions are
normalized motor commands. The third optimization variable sets the rate of
change of the rail reference, which the controller integrates into a
bounded position command for the plant.

The controller estimates current position from the last available position
and velocity. It issues neutral motors and the center rail target on missing,
stale or invalid measurements. The optimizer keeps the best bounded command
sequence it has evaluated. If it reaches the iteration limit or its
wall-clock budget, it uses that sequence or the shifted previous plan.
The timeout check runs during objective evaluations. The runner records
actual latency and deadline misses independently, so the execution time
frames the claims that can be made about the 20 ms control period.

## Run the paired benchmark

From the repository root, use a fresh output directory.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/run_cascade_screen.py \
  --cases depth-only turn-only combined-separated combined-overlap \
  --seeds 7 --position-noise 0.005 --position-delay 0.08 \
  --command-delay 0.04 --computation-latency 0.02 --success-tolerance 0.20 \
  --controller-factory rov_mjlab.controllers.mpc:MPCController \
  --output outputs/mpc-paired
```

For the carriage-model ablation, run the same settings with
`rov_mjlab.controllers.mpc:slew_only_mpc` and another output directory.
The 20 cm screen tolerance is for the provisional simulation. For an
experimental comparison, reserve seeds and conditions before tuning, and
choose final tolerances from the task requirements. Each trial logs solver
status, actuator commands and host timings alongside tracking metrics.

## Pilot results

All 12 trials across the paired screen and the ablation completed and passed
the provisional 20 cm threshold. The table reports full-episode position RMSE
in cm on the tuned development seed. The separate latency column is for the
MPC with rail lag.

| Case | Cascade | MPC with lag | MPC with slew only | MPC p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Depth only | 3.34 | 2.47 | | 12.15 |
| Turn only | 5.31 | 1.89 | | 13.90 |
| Separated | 5.33 | 2.44 | 2.29 | 14.66 |
| Overlap | 5.59 | 2.53 | 2.29 | 14.64 |

The lagged MPC exceeded the 20 ms period on 26 of 8,000 commands across the
four trials. Deadline counts in simulation include host scheduling effects.
The slew-only predictor had slightly lower error in these two combined cases.
During the depth-change phase, the difference between overlap and separation
was 0.69 cm for the lagged predictor and 0.35 cm for the slew-only predictor.
This pilot provides no evidence that the modeled lag improves tracking.

The recorded runs are in `outputs/mpc-v5-pilot` and
`outputs/mpc-v5-slew-pilot`. Three short open-loop comparisons check the
predictor against MuJoCo. Additional regressions cover missing observations,
bounded solver output, the timeout path and inward correction at the top
rail limit. Together with the existing cascade and maneuver tests, 18 checks
passed in WSL. Measurements from water are needed to validate the predictor
and to justify actuator and delay settings on Charlie.

The predictor and solver are replaceable through the MPC constructor.
Both implementations here execute on CPU. The measured control latencies
apply to the test machine, and parameters and actuator dynamics still need
identification for physical deployment.
