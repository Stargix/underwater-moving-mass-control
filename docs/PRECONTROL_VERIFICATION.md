# Pre-control verification for the provisional Charlie model

The CPU model and the cascade baseline provide a common starting point for
controller development. The benchmark uses the two-U2 provisional plant under
the assumptions in [the profile notes](THIBAULT_ROV_PROFILE.md). Its hardware
provenance pins the November design revision and records the mismatch between
the CAD thruster name and the BOM. The October geometry and inertia estimates
remain in use where the November drawing does not establish numerical values.

## Reproduce the check

From the repository root in the locked environment:

```bash
.venv/bin/python -m pytest -q -rs
.venv/bin/ruff check src tests scripts
.venv/bin/rov-sim validate --backend cpu
.venv/bin/rov-sim validate --backend gpu
.venv/bin/rov-sim preflight --config configs/thibault_rov_provisional.yaml
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/check_precontrol.py \
  --workers 4 --output outputs/precontrol-recheck --tracking-tolerance 0.20
```

The paired screen holds the 50 Hz command period, controller gains, seed,
observations and delays fixed while halving the physics step from 2 to 1 ms.
It uses seed 7, 5 mm position noise, 80 ms position latency and 60 ms total
fixed command and simulated computation latency. The cases run in still water.
The 20 cm threshold is a provisional screening tolerance in simulation. The
pool tolerance should follow the actual task and available clearance.

The script writes a summary with commit and tree status and separate records
for each case and step. Numerical limits are 2 cm maximum paired position
difference, 2 degrees maximum attitude difference, 3 mm maximum rail difference
and 1 cm difference in full-episode tracking RMSE. Host computation timing from
parallel runs is diagnostic. Measure deadline performance separately on the
deployment target. Treat the archived case outcomes as a one-seed development
screen when designing the final statistical comparison.

The CPU reference and GPU parity commands check the published reference model.
The Charlie open-loop tests cover forward thrust, both yaw directions, the
effect of thrust with a pitched nose and the rail endpoints and reversal at
both physics steps. Subsequent CPU/GPU tests include the Charlie actuator model.

## Executed results

In WSL Ubuntu-24.04, the existing suite passed all 70 tests. The three added
Charlie regressions passed in a separate run. Ruff passed on source, tests
and scripts.

The reference CPU comparison at 2 ms reached 0.828 mm position error and
0.05057 degrees attitude error against the independent integrator. At 1 ms
these fell to 0.414 mm and 0.02529 degrees. The 32-world Warp reference
comparison reached 0.00512 mm and 0.000482 degrees against CPU. The Charlie
preflight reported zero initial position mismatch and a rank-two direct
thruster wrench map.

The Charlie screen completed **28 runs covering all 14 cases**, with each
case passing at both steps. Across cases the largest differences between
steps were 1.98 mm position, 0.135 degrees orientation, 0.771 mm carriage
position and 0.071 mm in tracking RMSE. The largest position tracking error
was about 19.7 cm on `straight-descent-control`, close to the 20 cm screening
threshold. This trajectory deserves separate attention if the final task
requires tighter tracking. Local records are under
`outputs/precontrol-20261202/`, including `precontrol.json`.

## Before the experimental comparison

Trace the actual U2/ESC and rail response, review the balance and usable stroke,
and confirm sensing and delays with the team. Until those measurements are
available, evaluate robustness across explicitly identified simulation
assumptions. Compare candidate controllers with the same observations,
actuator constraints and scenario definitions. See
[pre-control readiness](PRECONTROL_READINESS.md) for the physical checks and
[the maneuver benchmark](MANEUVER_BENCHMARK.md) for the paired study.
