# Rail predictor confirmation protocol

Freeze this protocol and its source/configuration hash before evaluating seeds 401–410. This is a comparison within this simulation and this MPC, not a claim about all moving-mass vehicles or all controller tunings.

## Question and estimands

With the same nominal MPC settings, assess whether the actuator predictor (zero lag, generic 0.25 s lag, calibrated 0.1751145493 s lag) changes trajectory tracking for each combination of plant and maneuver. Do not assume superiority, equivalence, or a phase-compensation mechanism. Primary outcome: maximum absolute vertical tracking error over the whole 64 s episode, separately for combined and isolated descent, and nominal and soft-servo plants. The contrasts are paired `zero - generic` and `zero - calibrated` by seed; negative values favour zero. Report all ten pairs and each failure per condition; do not replace a failure with a numeric tracking error or silently drop it. Completed-pair differences are conditional on completion, so interpret them together with failures. With 10 seeds per cell, avoid claims of equivalence or broad generalization. Other comparisons and confidence intervals are exploratory and must be labeled as such.

The 10-step horizon (0.2 s per step), objective weights, solver and controller settings remain the primary experiment. Adaptive predictor results are a separate diagnostic, not a primary confirmatory contrast. No online latency-based hold is enabled in this campaign; the fixed simulated command and computation delays are 40 ms and 20 ms, respectively. The wall-clock 20 ms hold study is separate and is not proof of real-time feasibility.

## Corridor, gates, and failures

Evaluate the lateral (cross-track) ±0.05 m and vertical ±0.04 m corridor at every recorded sample from `t=0` through episode end. Use the first valid future horizontal reference tangent at startup and the previous valid tangent for later zero-speed samples. A phase-end gate requires a forward crossing within ±1 s of its scheduled time, within the same lateral and vertical limits. Full confirmation success requires completed duration, corridor compliance for the entire episode, and passing every defined gate. Record the legacy maneuver-onward success separately; do not mix it with the all-time criterion. The ±0.10 m along-track bound belongs to the legacy metric, not the two-dimensional corridor.

Record numerical/domain failures and exceptions; log each controller's solver status and separate problem construction, solver and full-call timing. Timing is wall-clock evidence on the host used, not a hardware real-time guarantee. Configuration metadata, source hashes and fixed noise/latency settings must accompany the results. Do not describe the first-order predictor as a physically identified actuator model without its qualification and validation.

## Development sensitivity (not confirmatory)

One shared horizon perturbation was run for all three predictors on the combined maneuver, both plants and development seed 301: horizon 8 (1.6 s) and 12 (2.4 s), compared to the existing pilot at horizon 10 (2 s). The maximum vertical errors in cm were:

| Plant | Horizon | Zero | Generic | Calibrated |
|---|---:|---:|---:|---:|
| Nominal | 8 | 5.540 | 7.743 | 7.135 |
| Nominal | 10 | 3.893 | 4.256 | 4.070 |
| Nominal | 12 | 3.931 | 3.949 | 3.942 |
| Soft servo | 8 | 8.272 | 9.081 | 9.105 |
| Soft servo | 10 | 4.064 | 4.498 | 4.315 |
| Soft servo | 12 | 4.054 | 4.073 | 4.062 |

All completed the simulator duration; this is not the same as meeting the corridor. The near tie at horizon 12 shows that effect size depends materially on horizon; it does not prove equality. This limited check does not test weight sensitivity, independently tuned controllers, unseen seeds or new geometries. There are no reserved-seed results here.

## Execution and analysis

From the repository root, using the established venv and a fresh path, freeze then run the exact same source:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_rail_predictor_study.py --phase reserved-a --output outputs/rail-confirmation-v1 --freeze
PYTHONPATH=src .venv/bin/python scripts/run_rail_predictor_study.py --phase reserved-a --output outputs/rail-confirmation-v1 --workers 3
PYTHONPATH=src .venv/bin/python scripts/analyze_confirmation.py outputs/rail-confirmation-v1
```

If the checkout has no local `.venv`, use the venv Python at `/home/barrendeiro/projects/rov-mjlab/.venv/bin/python`. The runner rejects a changed manifest or source/config/script hash on resume. It logs job exceptions and tracebacks; completed simulations also retain their status and any simulated failure. Each trial stores full metadata, controller and action logs. The analysis rejects incomplete campaigns and retains failed episode rows.
