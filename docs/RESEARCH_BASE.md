# Research base

## Choice and evidence

MuJoCo supplies articulated mechanics and rail reaction forces. The water model
adds Fossen inertia/Coriolis, damping and buoyancy; native fluid forces are off.
CPU is the reference, Warp a separately checked batch port.

FinsSim uses the same family of marine equations. Its pool results concern its
calibrated vehicle; changing engines would still require implementing our rail
and measuring our hull/actuators. The inspected Isaac Lab `physics/core.py`,
commit `67652ea3994f0d6bf3204203a07e55c72d555e94`, estimates acceleration to apply
added-mass forces explicitly. Here added inertia enters the mechanical solve.
Tests compare common damping and Coriolis terms against the actual pinned source
in `references/finssim/`. This supports the equations, not a claim
of equal or better physical fidelity than the complete FinsSim platform.

The inspected `_quat_rotate_inverse_xyzw` helper has a concrete discrepancy:
rotating a unit vertical vector at 45 degrees roll returns a vector with norm
greater than 1.4. A rotation must preserve norm. The regression records this
property of that exact revision; our rotations are checked against SciPy instead.
We do not reuse that helper or infer that other FinsSim backends/pool results
share the issue. See `test_pinned_finssim_rotation_discrepancy_is_explicit_not_copied`.

Sources: [paper](https://arxiv.org/abs/2609.23943),
[inspected code](https://github.com/IWIN-FINS/FinsSimIsaacLab/blob/67652ea3994f0d6bf3204203a07e55c72d555e94/source/finssim_isaaclab_tasks/finssim_isaaclab_tasks/physics/core.py).

## Implemented foundations

| Capability | Contract |
| --- | --- |
| Articulated carriage | Finite rigid mass, changing inertia, hull reactions, force-limited servo and soft stops. Independent 7-DOF energy/acceleration oracle retains dM/ds. |
| Independent motors | Normalized voltage per motor, published static curve and third-order response; full actuator memory. |
| CPU branching | `snapshot()` / `restore()` retains integration state, motor memory, rail reference and established current. Different configurations cannot share snapshots. |
| Episode initialization | CPU and full GPU-batch `reset(qpos=..., qvel=...)`; arbitrary valid attitude, velocity and rail position. |
| Causal observations | Seeded localization, fused attitude/gyro and encoder proxies; rates, delay, position dropout, filtered finite-difference velocities and sample ages. |
| Shared task | Smooth position/velocity references and time-indexed preview, no imposed attitude target. Smoothness alone does not prove trackability. |
| Disturbances | Runner owns constant current and finite-duration pushes; controller receives no schedule or actual external forces. |
| Timing | Explicit command-delay FIFO; separate computation durations and missed-deadline counts. |
| Records | Separate truth, measurements, requested/delayed/clipped commands, actual rail position, configuration, seed, package versions, source digest and failure status. |

`generic_rov.yaml` is the earlier **unmeasured design variant** on the published
BlueROV2 hull. The current hardware-specific but still provisional profile is
`thibault_rov_provisional.yaml`; it uses the U2 Mini endpoint data and the
latest Safe Plan CAD/BOM. Its inherited BlueROV2 hydrodynamic coefficients,
static interpolation and rail servo are assumptions, not measurements. The
older 0.70 kg weight, travel and servo gains remain assumptions too.
The 80 mm/s value limits reference slew, not physical carriage speed; actual
motion can overshoot. Internal motion does not change exterior water coefficients.
Hydrodynamic added mass does not add gravitational weight.

## Run

In `/home/barrendeiro/projects/rov-mjlab`, Ubuntu-24.04 WSL:

```bash
.tools/bin/uv sync --extra dev --extra rl --locked
.tools/bin/uv run pytest tests -q
.tools/bin/uv run rov-sim validate --backend cpu
.tools/bin/uv run rov-sim validate --backend gpu
.tools/bin/uv run python scripts/research_smoke.py
.tools/bin/uv run rov-sim preflight --config configs/thibault_rov_provisional.yaml
.tools/bin/uv run rov-sim demo --config configs/thibault_rov_provisional.yaml --scenario rail-characterization --duration 24 --viewer
```

The smoke script exercises motors, rail, current, a push, observation noise/delay
and command latency using scripted excitation. It is not a tracking controller
or a research result. Its sensor settings are test conditions, not hardware specs.

The `preflight` command is a configuration report, not a physical validation.
The rail characterization trace exercises the force-limited position-servo
proxy, not a model of the A4988/stepper. See `PRECONTROL_READINESS.md` for the
hardware decisions and measurements that remain open.

Controllers, when implemented, will use
`controller(observation, reference) -> Command` and
`run_trial(vehicle, settings, reference, controller, controller_name=...)` in
`rov_mjlab.experiments`. See `scripts/research_smoke.py` for a complete example.
Use a fresh controller instance per trial. Missing initial sensor channels are
explicit; velocity needs at least two delivered position measurements.
All methods should share observations, preview, constraints and model-fitting data.

`save_trial(trial, new_directory)` writes `metadata.json`, `truth.jsonl`,
`observations.jsonl`, `actions.jsonl`, and `controller_timing.npz`. Existing
directories are never overwritten. Failure records retain the valid prefix;
prefix RMSE is not a success or recovery metric. Computation overruns are logged,
not silently converted into variable command delays.

## Proposal experiments

The plant always includes the articulated carriage and motor dynamics. Simple
versus dynamic describes the controller's prediction model. Those predictors
and NMPC optimizers are still implementation work. Changing the plant between
controllers would confound the comparison. CPU branching supports future
rollouts but is not an automatic CasADi model. The GPU batch backend is not yet
a complete Gym training task and does not claim selective per-world resets.

Construct separate immutable configurations for plant/model mismatch. Establish
nominal tracking before recovery experiments; apply pushes where both methods
track acceptably before the push. Hold maneuver timing fixed and retain failures.
Use whole independent trials as samples, test timestep convergence, and repeat
selected conclusions under measured or explicitly assumed parameter uncertainty.

## Hardware measurements and scope

Measure hull/carriage mass, geometry, balance, displacement, actual joint travel,
motor command interface, forward/reverse thrust, response, dead zones and delay.
Fit carriage steps/reversals at several pitches using position feedback. Fit
observable hull terms and reserve entire sessions/maneuvers for prediction tests.
The T200 curve is a prior until the actual motors and voltage are known.

Record synchronized requested/applied commands, rail reference/position, measured
pose, validity and timestamps. Measure camera/attitude/encoder noise and latency.
The observation proxies do not model images, refraction, raw IMU signals or
sensor fusion. Camera geometry/refraction still require calibration.

Supported domain: fully submerged, spatially uniform constant current per episode.
Surface crossing is a failure. Waves, changing flow, wall effects, propeller wash,
CFD, cables and interacting vehicles require separate models/checks. Body wrenches
are available for numerical verification; experimental controllers only command
physical motors and rail. No trained controller or physical custom-hull validation
is claimed. See `MODEL.md`, `SOURCES.md`, and `VALIDATION.md` for evidence.
