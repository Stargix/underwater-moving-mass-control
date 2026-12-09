# Cruise confirmation runbook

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
