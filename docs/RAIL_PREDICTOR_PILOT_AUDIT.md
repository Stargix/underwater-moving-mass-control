# Development pilot audit

The original 48-episode pilot and the 12 corrected adaptive episodes completed.
The original adaptive output used the previous stop handling and is retained
only for diagnosis. Pair fixed results from `outputs/rail-predictor-pilot`
with corrected adaptive results from `outputs/rail-adaptive-recheck-v1`.
`scripts/audit_rail_predictor_pilot.py` writes the 36 paired contrasts and
12 corrected adaptive diagnostics to `outputs/rail-pilot-audit-v1`.

All 48 original episodes completed and passed the legacy tracking criterion.
The 12 corrected adaptive episodes also completed. These are development
episodes, two noise realizations in each configuration.

In the combined maneuver the mean changes in peak absolute depth error
over 24?56 s, in cm, are:

| Plant | Generic minus zero | Calibrated minus generic | Adaptive minus calibrated |
|---|---:|---:|---:|
| Nominal | +0.352 | -0.158 | +0.141 |
| Reduced servo stiffness | +0.493 | -0.217 | +0.681 |

The adaptive correction did not improve this tracking metric in these pilot
pairs. These descriptive differences do not establish a population result.

The corrected adapter reconstructed the plant's applied reference exactly
at saved precision on all 12 episodes. The controller uses delayed command
history and the configured slew and simulation step. The nominal and
reduced-stiffness profiles share the same reference slew. Near a physical
travel stop the estimator now clears its data and pauses. In corrected runs
the 1 s upper tau bound is still reached for approximately 5?17% of
controller ticks, depending on the episode. Causal reconstruction is
verified for this simulator configuration; the estimated tau and its
first-order model require independent predictive validation before stronger
interpretation. Averaging substep references is an approximation for a moving
reference and position errors can bias regression.

The fixed and frozen implementations were rerun on the same nominal plant,
combined maneuver, and seed 301. All 3,201 saved positions, rail positions,
and attitude vectors and all 3,200 requested motor and rail commands and
applied references were exactly equal in the saved records. Both solver
status counts were 3,194 converged and 6 invalid measurements. This
establishes equivalence for that run, not every possible run or deadline.

The three fixed factories use the same 10-step horizon, 0.2 s prediction
interval, solver, 60 iterations, 0.5 s diagnostic budget, action weights,
state weights, nominal vehicle, and normalized action scaling. Only tau is
changed. Both plant configurations use the nominal controller configuration.
The physical servo stiffness differs across plant configurations. The
0.5 s budget is offline and timing overruns do not change simulated latency.

The validation suite `tests/test_adaptive_rail.py tests/test_mpc.py
tests/test_physics.py` includes the stop and invalid timestamp regression,
and quadratic equivalence for the frozen controller. A physical actuator and
the identification model remain unvalidated. Additional phases in the audit
plan, including held-out carriage prediction and separately timed CPU
benchmarks, remain future work.
