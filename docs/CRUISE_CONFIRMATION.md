# Cruise confirmation runbook

The original S-dive timing result is historical. The launch below reproduces the
original interpolation and free boundary speeds. Use the matched S audit for
the paper's timing comparison.

## Corrected S-dive comparison

```bash
.venv/bin/python scripts/run_cruise_matched.py --output outputs/cruise-matched-s-v1
```

The audit compares the archived tangent signal to the original Hermite curve,
then uses a clamped cubic spline through the same positions. It checks the
course constraint between planning nodes and verifies the interpolated time law
on 6,401 samples against the nominal course, motor, rail travel, rail slew and
acceleration limits. Each method's initial and terminal reference speed is
fixed at the fastest feasible constant speed on the configured grid. Neither
method uses explicit trim preview. Each pairing shares plant, initialization,
controller, noise seed and output scoring. The terminal event is the first
crossing of the tangent plane at the endpoint after reaching 99% path progress.
A success stays within the 5 cm lateral and 4 cm vertical corridor through that
crossing and reaches it within 0.015 m/s of the common terminal speed target.
The terminal criterion uses the vehicle's longitudinal horizontal velocity
along the endpoint tangent.

The output contains the raw paired trials, `results.json`, `matched_s.pdf` and
`s_geometry_audit.pdf`.

The original Hermite curve gives a peak course rate of 0.500 rad/s at
0.185 m/s on 16,001 points. The rate inferred from the archived velocity is
0.385 rad/s at that speed. The corrected curve interpolates the same positions
and its peak is 0.4784 rad/s at 0.230 m/s, below the 0.480 rad/s planning limit.
The numerical margin is narrow and scoped to this curve and design limit.

In the historical planner, matching boundary speeds still leaves 3.35 s of
planned savings (23.67 vs 20.33 s). With the corrected curve the plans coincide
with either boundary protocol (19.04 s each). This identifies the interpolation
as the decisive change. Preserve the historical timing result as a diagnostic.

On the corrected curve all 80 rollouts pass the matched terminal and corridor
gates, covering 40 paired plant/seed combinations. Both methods average
19.043 s to the terminal plane. The maximum paired differences in saved
position, velocity and applied commands are zero at stored precision.
The maximum lateral and vertical errors are 3.78 and 2.41 cm. The largest
terminal speed error is 0.0104 m/s. The S is therefore a closed-loop tracking
and robustness case at the configured speed ceiling.

## Historical run

The confirmation campaign includes 240 episodes over two held-out routes, five plants, three methods and eight seeds (501–508). The nominal plant, positive buoyancy equivalent to 100 g, a 20% reduction in vertical drag, half rail slew and half servo stiffness are separate conditions. The geometry, planner and controller use the nominal model. Each actual plant starts from its own level-cruise trim. The S and independently prescribed helix remain held out from controller tuning.

The adaptive planner adds a cost on acceleration changes at weight 60. In the two development curves this reduced total variation of acceleration by 72% and 65% respectively. The mean finish times were 19.64 s and 19.86 s, compared with 22.77 s and 22.69 s for the envelope constant. Mean vertical RMSE increased from 0.647 to 0.682 cm and from 0.961 to 1.015 cm versus the previous adaptive profile, as sampled over time in this pilot. The confirmation reports horizontal-progress-weighted errors for both backends. The planning-only checks returned valid constant and adaptive schedules for both reserved routes.

In Ubuntu 24.04, run the development parity check before the confirmation:

```bash
cd ~/projects/rov-mjlab

PYTHONPATH=outputs/paper-option-1/evaluation-source/src OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python scripts/run_cruise_confirmation.py --mode parity --backend cpu \
  --output outputs/cruise-parity-prep-cpu-v1

OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/run_cruise_confirmation.py \
  --mode parity --backend cuda --output outputs/cruise-parity-prep-gpu-v1

.venv/bin/python scripts/report_cruise_confirmation.py \
  --cpu outputs/cruise-parity-prep-cpu-v1 --gpu outputs/cruise-parity-prep-gpu-v1 \
  --output outputs/cruise-parity-prep-v1.json
```

The comparator checks cohort identity, time grids, target references and status. Its acceptance windows are 2 mm of peak position separation, 0.2 mm of geometric RMSE difference, 0.06 s of finish time difference, 1 percentage point of coverage and maximum projected gradient of 0.01. Inspect rejected pairs before launching CUDA confirmation. The development check covers the nominal and slow-rate plants and the envelope constant and trim methods.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/run_cruise_confirmation.py \
  --mode confirm --backend cuda --output outputs/cruise-confirm-v1

.venv/bin/python scripts/report_cruise_confirmation.py \
  --runs outputs/cruise-confirm-v1 --output outputs/cruise-confirm-v1/RESULTS.md
```

Repeat the identical launcher command to resume. Each completed batch is committed via a directory rename, with a lock to prevent two runners from sharing the output. The manifest includes seed and route IDs, SHA-256 of references and code, resolved plant and nominal controller parameters, and the selected smoothing and solver settings. Retain the frozen CPU source and both reference archives. Add `--dry-run` to inspect the plan without starting episodes. CUDA requires the PyTorch installation in the current GPU-capable environment.

CPU uses the same cohort with `--backend cpu`, `PYTHONPATH=outputs/paper-option-1/evaluation-source/src`, and a different output directory. CPU and CUDA evaluate geometric scores through ordered path progress. The report tracks completion, coverage and failure causes. Time deltas only use seeds where both methods finish, and the table reports that denominator. Simulation failures are separate from tracking failures. Review solver residuals and failing cases before interpreting the reserved results.

After the reserved campaign, interpret the paired contrasts, check results near boundaries and review failures. Export final figures, archive the traces and write the claim to match the evidence. Extending coverage to NMPC, current disturbances or policy training is separate from this confirmation.
