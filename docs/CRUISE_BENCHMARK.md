# Cruise feasibility and reference benchmark

## 1. Measured operating points

The analysis is in the frozen CPU MuJoCo model of a positively buoyant vehicle with two fixed thrusters and a moving trim mass. The hydrodynamic and actuator parameters remain provisional. The envelopes are sampled operating points in this model.

The preparation runs 36 straight sweeps over three common thrust commands and three rail positions, on the nominal plant and three independent rail variants. Twelve additional runs probe both turn signs at two common commands and three rail positions on the nominal plant. Compare the 14–17 s and final 3 s blocks and apply the same tolerance to the standard deviation in the final block. The tolerances are 3 mm/s horizontal speed, 2 mm/s vertical speed, 0.025 rad/s yaw rate, and 1 mm rail position. Reject points that fail this check when drawing the steady curves. No reference speed is imposed during a sweep.

The perturbations shorten travel from ±70 to ±50 mm, reduce reference slew from 20 to 10 mm/s, or halve the servo position gain, one at a time. A step and reversal at cruise measure the applied reference, actual joint response, and their gap. The reference slew setting and the joint's measured peak speed are distinct. The complete traces and results are stored in the campaign. Neither curves connecting operating points nor a successful replay establish a continuous reachable set under disturbances.

## 2. Reference set and evidence

| Case | Role | Condition |
|---|---|---|
| Level cruise | Development positive control | Cruise at fixed depth in a straight line. |
| Straight dive | Development | An interior descent and transition back to level cruise. |
| Level turn | Development isolated control | Same yaw command schedule as the interior compound case, with baseline trim. |
| Curved dive | Development | Concurrent yaw and trim excursion, sharing the command schedules of the isolated maneuvers. |
| Curved near stop | Frontier | Same turn schedule, higher descent demand and limited forward rail margin. |
| S dive | Reserved from controller tuning | Opposite turns with unequal amplitudes and a descent. |
| Prescribed helix | Reserved from controller tuning | One sustained turn with depth change, prescribed independently and verified in nominal MuJoCo. |
| 16 s and 12 s stress dives | Stress | Independent analytic position and velocity references at constant horizontal speed. No successful replay has been established. |

For witnessed paths, solve the level cruise trim first. Construct the motor and slider commands offline with bounds and smooth changes. Run the plan in CPU MuJoCo and save the 3D reference. Replay the commands from the archived initial generalized position and velocity in a fresh simulation. The rail starts at its physical trim, the propulsor model is static, and neither motion resets nor auxiliary forces are used after the start. The result proves existence for each generated path in this nominal plant. It does not verify tracking by any tested feedback policy or in a different plant. The rail's inner servo remains active in all runs. The combined paths and isolated paths share **inputs** for diagnostic comparisons. Their realized geometric demands can differ due to coupling.

Use the generated positions and velocities together. The cubic Hermite loader in `scripts/plot_cruise_preparation.py` samples both consistently and exposes acceleration. Feed only the reference to candidate methods. The archived witness commands are for reproducing the feasibility result. Keep the S and prescribed helix out of tuning. The six constructively generated tasks use a 24 s observation span and end in forward motion. Returning to a level **rate** need not restore the original depth.

For tracking, evaluate steady cruise separately from any arrival or stop. The initial comparison is on the same geometry. Use transverse distance, depth error at projected progress, coverage and time to complete. Keep along-track time error only when a common clock is part of the test. Treat ±5 cm transverse and ±4 cm vertical as proposed corridors, document sensitivity, and report continuous errors as well. When the route is ambiguous in projection, use the known ordered segment rather than projecting globally to an intersecting branch. Measure rail reference and joint travel/rates separately. An independent case can be moved from stress to interior only after a valid witness with margin.

### Independently prescribed helix

A 0.78 m radius, 0.18 m/s horizontal cruise speed and 0.8 cm/s descent define the stationary part of the reference. The core prescribes one full turn over 27.23 s and a 21.8 cm depth change. Four-second blends lead into and out of simultaneous curvature and descent. The route starts and ends with level cruise. The nominal plant's measured sustained-turn envelope motivated these demands.

A perfect-state offline MPC rollout produces commands for the prescribed route. A fresh MuJoCo instance then executes those commands open loop from the archived initial state. This is a feasibility witness, not a feedback-control comparison. The replay gives 1.30 cm peak horizontal cross-track error, 0.73 cm peak vertical error, 0.51 cm peak along-track error, and 1.18 cm peak radius error through the core. In the prescribed core's time window it covers 0.9984 turns. The minimum margin to the rail reference bounds is 21.3 mm, and the largest absolute motor command is 0.360. The reference remains separate from the replay data and commands. `CruiseReference` loads the prescribed position and consistent velocity and keeps the terminal cruise preview beyond the scored interval.

The top projection revisits the same bearing after one turn, at a different depth. For geometric scoring use ordered phase along the route and use depth at the matched phase. Avoid a global nearest projection in XY that can assign the last points of the turn to its start.

## Reproduce

```bash
export PYTHONPATH=outputs/paper-option-1/evaluation-source/src
.venv/bin/python scripts/prepare_cruise_benchmark.py --workers 12 --output outputs/cruise-preparation-new
.venv/bin/python scripts/plot_cruise_preparation.py outputs/cruise-preparation-new outputs/cruise-figures
.venv/bin/python scripts/validate_cruise_helix.py --output outputs/cruise-helix-new
```

The campaign saves an index, per-operating-point traces, actuator episodes, and the reference and command archives. The figure script produces PNG and PDF.

## Next steps

3. Compare fixed speed, a constant speed chosen using the envelope, and a profile with preview that changes speed and prepares trim. Keep the follower and geometry common. Decide whether the preview pays for itself using geometric error, coverage and transit time.
4. Freeze tuning, hold out the S, the prescribed helix and plant variants, and repeat the informative comparisons with independent seeds. Vary buoyancy and vertical hydrodynamics, then evaluate actuator response and current separately where relevant.
