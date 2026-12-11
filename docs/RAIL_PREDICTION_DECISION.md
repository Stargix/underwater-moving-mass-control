# Rail prediction and actuator diagnostic - development decision

The calculations below are exploratory simulated diagnostics. They do not
open the reserved tracking seeds. The two simulated plants differ in servo
stiffness and the controller retains nominal parameters. The actuator values
are provisional.

## Carriage prediction

Data are in `outputs/rail-prediction-validation-v1/`. The generator saves
four command sequences (step, reversal, forward thrust and near stops) for
each plant. They are separate from the fitting rollout. The reversal repeats
the earlier archived -30 mm pattern with a further segment, so it is not
a previously unseen pattern. These tests use noiseless simulated positions.

`prediction.csv` scores one-step error at 20 ms, initializing from the
measured current position and using the mean of observed reference endpoints
to approximate the changing reference over the step. The adaptive value
used for each prediction is updated only after the sample is observed.
The applied reference history is available to this offline diagnostic.
An actual MPC does not know future plant observations.

`horizon_rmse.csv` uses the actual ReducedPredictor with 0.2 s steps and
its 0.1 s internal integration, with the measured future reference summarized
by a constant rate over each 0.2 s interval. Each forecast starts from the
measured rail position and reference. The adaptive tau is frozen across each
forecast horizon. This isolates carriage prediction given input history; it
does not evaluate full state forecasts or identify input-rate effects at
higher resolution. At 2 s there are only two to seven non-overlapping windows
per sequence. Longer independent sequences are needed for precise conclusions.

In the reversal at 0.2 s, nominal RMSE in mm is 2.957 (zero lag),
0.561 (generic), 0.645 (calibrated), 0.683 (adaptive). With reduced
stiffness it is 5.528, 1.290, 2.345 and 0.832, respectively. The generic
wins this particular nominal 0.2 s diagnostic even though the calibrated
model wins the 20 ms one-step diagnostic. At 2 s under reduced stiffness the
same ordering yields 5.390, 2.086, 3.272 and 0.835 mm, using three
non-overlapping forecast windows. Predictor accuracy depends on horizon and
input discretization.

The adaptive model improves carriage prediction in several altered-servo
sequences, with exceptions including the 2 s step. On the combined tracking
pilot it increases the peak vertical error relative to fixed calibrated by
0.141 cm nominal and 0.681 cm altered, mean of two paired seeds. Earlier
pilot tau reaches its 1 s bound in some intervals. The recorded facts do not
demonstrate the cause of the degradation.

## Control and actuator diagnostics

`outputs/rail-diagnostics-v1/diagnostics.csv` contains 48 per-episode
controller timing and actuator summaries, combining the fixed pilot with
the corrected adaptive episodes. All used 8 parallel workers. Across all
four methods no motor-command magnitude saturation is recorded. The minimum
reported symmetric yaw margin at the applied total thrust over a whole
episode is 0.547 N m or higher. This is a geometric available-margin
calculation based on the static force model. The results do not establish a
demand-direction, phase-specific causal attribution.

Controller-call p95 across parallel pilot episodes spans 13.32-15.23 ms.
At a 20 ms deadline, recorded misses total 135, 130, 161 and 178 for zero,
generic, calibrated and adaptive, respectively, across 12 episodes each.
These measure full controller wall time under shared CPU load; simulated
actuation latency is fixed and does not incorporate missed deadlines. The
solver time is not separately recorded.

One isolated calibrated, nominal, combined episode (seed 301) reports
3,200 calls. Full controller p50/p95/p99/max are 9.62/15.98/23.03/41.04 ms
with 65 calls above 20 ms. The solver was allowed a 0.5 s diagnostic budget.
These data do not validate deployment deadlines.

## Decision

The current development comparison does not show a material tracking benefit
for either scalar adaptation or fixed lag. The best combined tracking peak
among these four variants is zero lag. Calibrated versus generic improves
the peak by 0.158 cm on nominal and 0.217 cm on reduced stiffness, means
over two paired seeds. Both are below the planned 1 cm descriptive scale.

A defensible next hypothesis is a constrained model-fidelity study with the
three fixed predictors. Its key result could be a mismatch between prediction
accuracy and tracking performance. The pilot is insufficient to promise a
general tracking improvement, so retain this as a descriptive or exploratory
hypothesis and decide the confirmation design before accessing the reserved
seeds. The adaptive result is a negative development result, with the
estimator and its bounds exposed. If an adaptation contribution is
required, investigate estimator bias and input discretization using new
development data before a new reserved test.

Before a paper claim, resolve the runner and analysis work in the follow-up
plan, verify corridor and gate calculations, freeze the configuration and
manifest, and choose an independent confirmation cohort. The study is
simulation-only and neither hardware transfer nor timing compliance is proven.
