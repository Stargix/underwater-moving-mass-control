# Paper closeout: trim rate and time-indexed tracking

Working title: **How Internal Trim Rate Limits Shape 3D Trajectory Tracking in a Two-Thruster Underwater Vehicle**

The study asks how a limit on the carriage reference rate affects 3D tracking, and how much additional vertical tracking error follows from adding a timed turn to an otherwise identical descent. The vehicle model has differential fixed thrust and maps carriage position to trim and pitch. The intervention at 10 mm/s changes the slew limit of the simulated carriage **reference**, not a hard speed bound on joint motion.

## Evidence and decision rule

- The earlier confirmation compares a 20 mm/s nominal plant with a 10 mm/s plant, with the same predictive controller and paired position noise. At a 5 cm vertical tolerance the aligned combined case moves from 8/8 to 1/8 successes. The slow-plant aligned depth-only reference passes 3/8 and the earlier descent followed by a turn passes 8/8. At 6 cm the counts are 8/8, 5/8, 7/8, and 8/8 respectively. The figure uses peak error in the descent window; the success marker uses the continuous corridor and all applicable gates over the scored episode. These windows differ.
- The five-phase study moves the descent around the episode. Before each descent, the vehicle can already have a different carriage position and pitch. Treat this as a test of maneuver scheduling with its associated history.
- The fixed-clock test fixes the descent at 24–40 s in every descent condition. The 90° turn lasts 8 s and starts at 12, 28, or 44 s. All episodes run 64 s. Use the episode reset and a common initial reference segment. The earlier turn may change the state entering the descent; that history belongs to the intervention. No state reset is applied just before the descent.
- Pair by plant and seed (201–204), with matched turn-only controls and a shared depth-only control for each plant and seed. The primary contrast is the change in peak depth error over 24–40 s, in centimeters. Treat pass counts and gates as secondary. A turn after 44 s should have a negligible effect in the descent window because it lies outside the MPC horizon during the window. Report individual seeds. A change of around 1 cm is material relative to the original 5 cm tolerance; treat that as a descriptive scale rather than an equivalence test.
- Show left/right command limits and available yaw margin during the turn before claiming competition for thrust. Keep the findings conditional on this simulator, tuned controllers, two fixed plant profiles, and observation noise. Four new seeds represent repeat tests under those profiles.
- The earlier matched-rate MPC changes the units of the optimized rail action relative to the fixed penalty. Report it as a controller configuration change. Attributing its effect to prediction accuracy alone requires a new controller ablation in fixed physical units.
- Report the NMPC as an offline diagnostic with actual wall times. The current MPC versus cascade results characterize the complete controllers. They do not isolate the effect of joint optimization. Broader transfer or learning claims need evidence beyond these runs.

## Figures and captions

The publication figures, linked literature and English captions are described in
[Fixed-clock results for the paper](FIXED_CLOCK_PAPER_FIGURES.md). The original
plots below document the earlier analyses.

**Final fixed-clock result.** All 56 trials completed and used the same frozen evaluation source. The mean depth-only peak was 3.33 cm on the nominal plant and 5.26 cm on the slow plant. Adding the aligned turn increased the peak by 0.41 cm on the nominal plant and 0.34 cm on the slow plant. Every paired aligned difference was positive. The later turn changed the peak by zero in all pairs because it was outside the prediction horizon during the descent. On the slow plant the aligned case and the isolated descent each passed 1/4 episodes, and their matched turn-only control passed 4/4. Under this protocol the main difference is the sensitivity of depth tracking to the actuator limit. The aligned turn adds a smaller penalty on both plants. The earlier benefit of doing depth first should be stated for its original episode schedule. This experiment keeps the descent clock fixed and yields a much smaller change from shifting the turn. The results support limited claims about this controller, two simulated plant profiles and the tested maneuver.

See `FIXED_CLOCK_RESULTS.md` for the full table and `fixed_clock_pairs.csv` for the individual comparisons.

1. **Protocol.** Commanded horizontal course rate and descent rate in the three fixed-clock conditions. The shaded interval is the common depth maneuver. The isolated controls remove one maneuver while preserving the others' clock.
2. **Original confirmation.** Peak absolute vertical error within each descent for seeds 41–48. Bars show means, and markers encode the full-episode result at the original thresholds. The dotted line is the vertical corridor tolerance. A failure below the line may arise outside the descent window, at a gate, or on another axis.
3. **Mechanism traces.** Matched seed 41, aligned at descent onset. The shaded interval indicates the depth maneuver. Plot the signed depth tracking error, carriage position and applied reference, pitch and horizontal speed. Seed 41 is the first confirmation seed, selected by index rather than outcome.
4. **Fixed-clock contrast.** Within-plant paired change in peak vertical error produced by adding a turn to the depth-only reference. Each point is one seed, and bars are means. Positive values indicate greater peak error with the turn. Use together with the per-seed CSV and the full-episode pass counts.

## Reproduce

From the repository root in Ubuntu 24.04, with the existing frozen evaluation source available:

```bash
export PYTHONPATH=outputs/paper-option-1/evaluation-source/src
.venv/bin/python scripts/run_fixed_clock.py --workers 12
.venv/bin/python scripts/plot_rail_paper.py --output outputs/rail-paper-figures
```

The script creates PNG and vector PDF versions. It produces the fixed-clock contrast only after all 56 unique trials are present. The earlier archive and the configuration and metrics files accompany the experiments. Figures and CSV are derived from the stored logs and indexes.

**Research standard for this project.** Try to disprove the explanation before using it in the paper. Investigate alternative explanations that can change the conclusion. Prefer a controlled test and visible evidence to additional scenarios that cannot settle the question.
