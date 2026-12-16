# Follow-up: rail model, phase and path timing

Run from the WSL repository root. The launcher uses the frozen source at
`outputs/paper-option-1/evaluation-source/src`, the same position noise and
delays as the prior confirmation study, and the slow-rail plant throughout.
This is a synthetic sensitivity study, not a physical measurement.

```bash
.venv/bin/python scripts/run_rail_followup.py --dry-run
.venv/bin/python scripts/run_rail_followup.py
.venv/bin/python scripts/analyze_rail_followup.py outputs/rail-followup-v1
```

The default is 392 trials (eight sensor-noise seeds): 240 nominal-model phase
trials, 120 matched-model phase trials, and 32 path-timing trials. MPC is run
on CPU and can take a long time. Progress counts appear every ten seconds.
Interrupt with Ctrl+C and rerun the same command to resume. A manifest checks
the frozen Python source, runner, configuration files, seeds and durations;
changing these requires a new `--output`. Keep the environment/dependencies
unchanged when resuming. Existing results are not overwritten.

For a smaller exploratory run, use a separate output, e.g.:

```bash
.venv/bin/python scripts/run_rail_followup.py --seeds 101 --output outputs/rail-followup-smoke
.venv/bin/python scripts/analyze_rail_followup.py outputs/rail-followup-smoke
```

## What is compared

1. **Knowledge of actuator limit:** the same slow plant and same seeds, with
   slew MPC configured using either the original or the slow reference rate.
   The plant does not change. This isolates the effect of that model parameter
   in this simulated setup, not the effect of a learned model. This matched
   variant does not calibrate a full actuator dynamics model.
2. **Relative timing of a turn and depth change:** five phases with identical
   primitive magnitudes/durations and matched isolated turn-only and depth-only
   controls for each phase. Check isolated controls before interpreting failures
   as evidence of a combined-demand interaction. The cascade is included for
   the nominal-model phase study. Default turn and depth durations are 8 and 16
   seconds; alternatives can be explored using `--turn-duration` and
   `--depth-duration` with a different output directory. Changing duration is
   exploratory and must be reported.
3. **Timing on the same path:** `spatial_s` and `spatial_s_variable_speed`
   use the same underlying geometry and direction with different time
   parameterizations, on the slow plant with matched seeds and controllers.
   This changes speed/acceleration and time demands; it is not a pure test of
   geometric path-following independent of time.

The analysis writes descriptive group means in `followup_summary.csv` and
seed-paired matched-versus-nominal MPC outcomes in `matched_model_pairs.csv`.
It also reports trial counts, including incomplete runs. Per-trial telemetry and
all original metrics are in each stage's directories and `summary.json`.
Inspect paired cases and failures, not only means. Noise seeds represent draws
under one synthetic model and cannot establish generalization across vehicles.
The script makes no claims of statistical significance or real-world validity.
