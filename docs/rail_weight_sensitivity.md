# Development-only calibrated MPC weight sensitivity

The existing confirmation campaign compares predictors with identical settings. This exploratory check asks whether changing the calibrated controller's weights affects that comparison. It uses the combined maneuver, nominal and soft-servo plants, and development seeds 301 and 302. Reserved seeds 401–410 were not used here. Four calibrated weight settings were run, 16 completed episodes in total. Each is paired with the pre-existing zero-predictor development episode for the same plant and seed.

The nominal MPC uses a 10-step horizon with a 0.2 s step and a 0.5 s solver budget. `vertical_x2` doubles the stage weight on vertical position error. `rail_effort_half` halves the diagonal weight on the normalized rail action, which controls the rail-reference rate; it does not halve the separate action-change penalty. The fourth setting combines both changes. No claim of optimal tuning or independently tuned baselines follows from this small grid.

| Calibrated weights | Mean difference vs zero (cm) | Range across 4 pairs (cm) | Pairs with lower peak than zero |
|---|---:|---:|---:|
| Shared | +0.218 | +0.178 to +0.251 | 0/4 |
| Vertical ×2 | -0.046 | -0.234 to +0.134 | 2/4 |
| Rail-action cost ×0.5 | -0.064 | -0.146 to +0.007 | 3/4 |
| Both changes | -0.099 | -0.291 to +0.078 | 2/4 |

The values are full-episode maximum absolute vertical error, `calibrated - zero`: negative favours calibrated. The calibrated shared-weight episodes reproduce the pilot peak values. All 16 simulations completed; completion does not imply passing the full-time corridor. On average over the four episodes, total variation in the two motor commands was approximately 248 for shared weights, 288 with vertical ×2, 249 with rail-action cost ×0.5 and 287 with both. These are dimensionless summed normalized command increments, not energy; motor saturation was zero in all four aggregates. Thus a lower peak can coincide with more motor activity, and no overall error–effort superiority has been established.

These development results weaken any claim that the zero-lag predictor is intrinsically superior: the relative result changes when calibrated weights change. They do not invalidate the frozen shared-weight confirmation; they constrain its interpretation. Selection using these same development episodes is exploratory and does not support a confirmatory claim about a newly chosen tuning. The different wall times observed under parallel runs are not comparable as real-time measurements.

Run from the checkout with `PYTHONPATH=src:scripts` and `python scripts/run_weight_sensitivity.py --output outputs/NEW_DIRECTORY --workers 3`. Full traces, protocol, individual metrics and paired comparisons are in `outputs/rail-weight-sensitivity-dev-v2`. The failed first attempt remains separately in `outputs/rail-weight-sensitivity-dev-v1`. The original reserved results have not been altered. Adding this exploratory source file changes the source hash used by the frozen confirmation runner; resume that campaign from commit `0a411d3` in a separate checkout if ever needed, without modifying its frozen manifest.
