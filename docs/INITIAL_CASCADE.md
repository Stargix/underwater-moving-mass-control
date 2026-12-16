# Initial trajectory and cascade baseline

This note documents the first straight-advance/depth-change task and the
feedback cascade that uses the causal observation and trial interfaces. The
CLI now defaults to the fixed `depth-only` case in
`MANEUVER_BENCHMARK.md`; the original `StraightDepthManeuver` remains available
as the earlier pilot reference. Neither trajectory establishes that the
provisional ROV is calibrated or pool-trackable.

## Task definition

`StraightDepthManeuver` starts at the configured world position, ramps forward
speed to 0.18 m/s over 6 s, holds level for 2 s, descends 0.12 m over 18 s,
then advances at constant depth for 4 s. Both transitions use the quintic

\[
S(a)=10a^3-15a^4+6a^5,
\]

with zero velocity and acceleration at each endpoint. Position, velocity, and
the analytic acceleration are available to a controller; `preview` preserves
the existing reference API. The task isolates pitch/thrust coordination before
adding yaw maneuvers. Its speed, timing, and depth are development choices from
the technical note, not experimentally established limits.

## Controller structure

`CascadeController` accepts only the observation dictionary and reference.
The position guidance produces forward and vertical speed commands. A
look-ahead heading law converts cross-track error to a yaw target, with the
reference course rate supplied as feedforward to the yaw-rate feedback. Inner
feedback consists of forward-speed PI, heading PD/PI, and pitch-to-carriage
PD/PI. Integrator back-calculation uses the force/moment and rail targets after
allocation or limits. If required measurements are missing, invalid, or older
than the configured maximum, the controller commands neutral thrust and holds
the measured rail position.

Pitch feedforward solves the vertical component of a planar quasi-steady force
balance over the rail-reachable pitch interval. The calculation uses diagonal
rigid-plus-added mass, the configured linear and quadratic surge/heave drag,
and net buoyancy. Carriage trim follows from balancing the buoyancy moment and
the moving-mass gravity moment. The inverse model omits 6-DOF cross-coupling,
rotational acceleration, carriage reaction forces, motor response, and
identified sensor error; closed-loop feedback handles residual error, and the
logged `pitch_root_feasible` flag shows when the reduced force balance has no
root inside the available rail travel. It is a feedforward estimate, not the
simulator plant and not a source of hidden state.

The two-motor allocator derives its force/yaw mapping from the configured
thruster geometry. It clips surge first, then computes the exact feasible yaw
interval under the per-motor force limits. Requested and allocated force,
moment, motor commands, saturation flags, pitch, and carriage references are
saved in `controller.jsonl`. Controller gains and the complete trajectory and
sensor configuration are stored in `metadata.json`.

## Run and interpret

```bash
uv run rov-sim track --config configs/thibault_rov_provisional.yaml
```

The command writes a new result directory under `outputs/trials/`, prints
overall and per-phase position errors, and returns a nonzero status if the
simulator exits its domain. Each run records source digest, seed, model
configuration, gains, observations, truth, actions, controller diagnostics,
and computation time. The truth and disturbance schedule are kept out of the
controller observations.

Treat the first run as a sign and feasibility check. Inspect the requested vs.
measured rail motion, pitch and speed tracking, saturation, phase-wise depth
error, and controller timing before tuning. The 0.02 m/s reference slew and
rail servo are still provisional proxies. Do not use the resulting performance
as evidence of physical ROV performance or of a calibrated model. Before
physical tests, replace the assumed motor curve and rail dynamics with measured
values and verify the electrical limits in `docs/PRECONTROL_READINESS.md`.

## Literature basis

The marine force-balance terms follow the standard marine-craft model described
by Fossen. The moving-mass trim and coupled-body context are informed by
Leonard and Graver and by Rambech et al. The heading law follows the
line-of-sight guidance structure of Fossen and Pettersen. The force-box
allocation and anti-windup follow established marine control-allocation and
integrator anti-windup methods. These works motivate the components; they do
not validate the present reduced model or its gain values.

References and DOIs are listed in `docs/SOURCES.md`.
