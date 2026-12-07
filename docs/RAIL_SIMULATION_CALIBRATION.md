# Calibration of the simulated carriage

The first-order predictor parameter is fitted to the MuJoCo servo proxy in
`configs/thibault_rov_provisional.yaml`. The applied slew-limited reference is
the input. The simulated carriage position is the output. All runs start from a
fresh plant. The fitting sequence is a 20 mm positive step for 2 s, a 20 mm
negative step for 3 s, and a return to zero for 2 s. The reference is subject
to the plant's 20 mm/s slew limit. The first-order predictor is fitted at 50 Hz
by minimizing position RMSE with tau between 0.001 s and 3 s.

| Sequence | Fitted 0.175115 s | Slew-only | Fixed 0.25 s |
| --- | ---: | ---: | ---: |
| Fitting sequence | 0.421 mm | 2.469 mm | 1.104 mm |
| Held-out reversal, ±30 mm | 0.319 mm | 2.811 mm | 1.203 mm |
| Held-out reversal, ±25 mm with motor command 0.15 | 1.111 mm | 3.333 mm | 1.433 mm |

Reinitializing the fitted model from the observed carriage at each horizon
gives final-position RMSE of 0.269 mm at 0.2 s and 0.284 mm at 2 s on the
held-out reversal, and 0.907 mm and 0.060 mm on the forward sequence. These
forecasts use the recorded future reference as input. The 2 s estimate uses
few non-overlapping windows and is a diagnostic rather than a precise
generalization estimate.

The predictor variants are available through `calibrated_rail_mpc` and
`calibrated_rail_nmpc`. The `offline_calibrated_mpc` and
`offline_calibrated_nmpc` factories use a 0.5 s wall-clock budget and 60 solver
iterations to diagnose optimization separately from the 20 ms control period.
Their computation times must be reported along with their tracking results.

The numerical values are from `scripts/calibrate_rail.py` on the nominal
configuration. The command below saves raw position and reference signals as
NPZ and the fit metrics as JSON in a fresh directory.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/calibrate_rail.py \
  --output outputs/rail-calibration-new
```

These sequences characterize an assumed simulated actuator. The fitted
constant is a fixed nominal predictor for the controller comparison; altered
plant profiles do not trigger refitting. The predictor integrates at 0.1 s
substeps during MPC, whereas fitting uses 0.02 s samples. The fit therefore
does not replace a held-out check of the complete MPC predictor, especially
near travel stops or under altered actuator dynamics.
