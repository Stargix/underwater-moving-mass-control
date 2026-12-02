# Deterministic maneuver benchmark

## Question and scope

The first comparison asks whether jointly anticipating thrust and moving-mass
motion helps when a turn and a depth change demand the same two fixed thrusters.
The causal contrast is the change in controller performance from separate to
combined maneuvers, and whether that change depends on how strongly the reference
demands overlap. A single difficult 3-D trajectory cannot answer this: it would
mix turn tracking, depth tracking, and their interaction. The benchmark therefore
keeps each primitive fixed and varies only its timing in the combined cases.

The question is deliberately narrower than whether 3-D tracking is new. Smooth
inertial references, 90-degree turns, vertical positioning, and helices already
appear in AUV studies. Bhat et al. include these maneuver families on SAM, whose
thrust vectoring and variable-buoyancy actuation differ from the proposed fixed
thrusters and moving-mass pitch system. Their results motivate tasks, but neither
validate this model nor establish novelty for the present comparison
([Bhat et al., 2023](https://doi.org/10.1002/rob.22218)). Underactuated AUV work
also motivates smooth planar paths and course-following control
([Repoulias and Papadopoulos, 2007](https://doi.org/10.1016/j.oceaneng.2006.11.007);
[Fossen and Pettersen, 2014](https://doi.org/10.1016/j.automatica.2014.10.018)).

## How the published experiments inform this benchmark

| Source | Published task | Design choice for this ROV |
| --- | --- | --- |
| [Bhat et al. (2023), Sec. 4, Figs. 6 and 8, Table 3](https://doi.org/10.1002/rob.22218) | Separate 90-degree turn and helical inspection in simulation. The tank experiment tests joint pitch and depth regulation with trim and variable buoyancy. | Use a planar turn as a control case and combine it with a depth transition. Record actuator effort and vertical response through the maneuver and hold. SAM's thrust vectoring and variable buoyancy give it capabilities that our fixed thrusters and longitudinal mass do not provide. |
| [Chai et al. (2026), Secs. 2 and 4](https://doi.org/10.1016/j.oceaneng.2026.124305) | Depth control with a screw-driven longitudinal moving mass. The evaluation considers actuator travel and velocity limits and compares against a PID with anti-windup. | Characterize depth tracking in isolation before combining it with yaw. Inspect carriage motion and clipping alongside depth error. The stepper's travel rate and hysteresis still need measurements on our vehicle. |
| [Muto et al. (2025)](https://doi.org/10.1109/ICM62621.2025.10934859) | Simulated position and attitude control of a two-thruster AUV whose moving mass compensates pitch. The thrusters can rotate. | Log the pitch and carriage response when using the same fixed motors for forward thrust and turning. The paper's steerable thrust cannot establish our depth or turning limits. |
| [Mahmoudian and Woolsey (2013), Sec. 5](https://doi.org/10.1515/nleng-2012-0011) | Simulated glider sequences with straight and turning segments, comparing feedforward with feedforward plus feedback. | Keep a feedback baseline with feedforward and include isolated and combined primitives. Buoyancy-driven glider response times do not set the timing of our propeller-driven reference. |

The original 0.12 m trajectory is a small-motion integration check. It was
chosen during development, rather than derived from the papers or a vehicle
capability measurement. The duration sweep below changed rates at that same
amplitude. Its motor peak cannot by itself establish a meaningful depth-tracking
test or show that yaw and depth were competing for thrust.

## Reference construction

The original primitive cases use the configured initial pose, 0.18 m/s peak
horizontal reference speed, a 6 s
quintic acceleration, a 4 s stop beginning at 36 s, and a 40 s episode. The turn
is a 90-degree quintic heading change over 8 s, from 14 to 22 s. A depth transition
moves 0.12 m over 8 s. Each quintic uses
$S(a)=10a^3-15a^4+6a^5$, which starts and ends with zero velocity and
acceleration. Horizontal position is obtained by integrating forward speed along
the heading profile, with quadrature split at every phase boundary so the
integral respects the piecewise-smooth reference. These choices define a
reproducible simulation task; they are not measured performance limits or values
prescribed by the cited papers.

| Case | Turn | Depth reference | Purpose |
| --- | --- | --- | --- |
| `depth-only` | none | 0.12 m down, t=14–22 s | Isolate pitch/depth tracking |
| `depth-reversal` | none | 0.12 m down, then 0.12 m up, t=10–26 s | Check pitch/depth reversal |
| `turn-only` | 90°, t=14–22 s | none | Isolate yaw tracking |
| `combined-separated` | 90°, t=14–22 s | 0.12 m down, t=22–30 s | Same tasks with zero rate overlap |
| `combined-partial` | 90°, t=14–22 s | 0.12 m down, t=16–24 s | Shifted profiles with partial rate overlap |
| `combined-overlap` | 90°, t=14–22 s | 0.12 m down, t=14–22 s | Matched profiles with greatest rate overlap |
| `combined-reversal` | 90°, t=14–22 s | 0.12 m down, t=10–18 s, then up, t=18–26 s | Turn with a change in pitch direction |

The reference-level overlap index is

$$
\Omega_{\rm ref}=\int
\frac{|\dot\psi_r(t)|}{\max_t|\dot\psi_r(t)|}
\frac{|\dot z_r(t)|}{\max_t|\dot z_r(t)|}\,dt.
$$

It is zero for the separated case and increases as the two rate profiles align.
It describes reference timing, not actuator forces. Since the mass may need to
move before the depth rate peaks, inspect the saved rail, pitch, yaw-moment, and
thrust traces to assess actual coordination. The normalized co-activity scalar
was removed because its per-trial normalization made cases hard to compare.

The `depth-reversal` case checks return to the initial depth. `combined-reversal`
also overlaps the turn with downward and upward transitions. The benchmark does
not assume that the chosen 0.12 m, 8 s transition is reachable; the initial run
screens that against the provisional vehicle and actuator limits.

## Continuous-turn and reversal families

The continuous-turn family uses one smooth revolution with the same radius,
horizontal speed, timing, and start/stop profile across three paths. The helix
case adds a monotonic 0.40 m descent to the circle. The circle control keeps
the same horizontal circle at constant depth, while the straight-descent
control keeps the helix's vertical profile and speed but removes horizontal
curvature. These controls show whether an error is mainly associated with
circular tracking, depth change, or their combination.

The initial simulated design uses a 0.75 m radius, 0.18 m/s peak horizontal
speed, and a 4 s smooth ramp at each end. One revolution takes about 26.2 s at
constant speed, so each trial lasts about 30.2 s including the ramps. The
vertical profile in the helix and straight control descends 0.40 m over the
same normalized revolution. This radius requires room for a 1.5 m centerline
diameter plus vehicle clearance; it is a simulation design point until pool
space and vehicle clearance are measured. These numbers are not taken from
Bhat et al. or claimed as hardware limits.

The S-turn family checks a change in turn direction at the same time as a
change in depth direction. The planar S case contains the horizontal path
without depth motion; the depth control performs the matched down/up movement
without turning. The aligned case combines the two, with the depth reversal at
the turn-direction reversal. The offset case shifts the complete down/up
profile 2 s later, leaving the S-turn unchanged. The shared profiles use two
opposite heading changes of 60 degrees and a 0.25 m descent followed by a
0.25 m ascent, each over 16 s. Start and stop ramps are smooth. The timings and
amplitudes are initial simulation choices; screen tracking and rail use before
treating them as feasible tasks.

These additions complement the 90-degree turn/depth overlap family above:
the isolated paths identify which primitive fails, the paired helix controls
test sustained curvature with depth motion, and aligned versus offset S paths
test how the controller handles simultaneous reversals. They do not establish
that these reference shapes are novel or that the provisional vehicle can
follow them.

Run a single recorded viewer trial with, for example:

    uv run rov-sim track --config configs/thibault_rov_provisional.yaml --case helix --viewer
    uv run rov-sim track --config configs/thibault_rov_provisional.yaml --case s-aligned --viewer

Run the expanded families through the existing cascade screen:

    uv run python scripts/run_cascade_screen.py --cases helix circle-control straight-descent-control s-planar s-depth-control s-aligned s-offset --seeds 7 --position-noise 0.005 --position-delay 0.08 --command-delay 0.04 --computation-latency 0.02

One seed is only a software and reachability screen. Paired seeds, parameter
variants, a frozen baseline, and predeclared tracking tolerances are still
needed for controller comparisons. The helix and S families have not yet
received a cascade pilot and should not be treated as validated benchmarks.

## Controller comparison and evaluation

The cascade and NMPC must receive the same state estimates, timed position
reference and preview, simulated plant, actuators, and command limits. Each
controller may use its own prediction model; those models must be documented
and compared on the identical plant. The cascade
uses line-of-sight position guidance, yaw feedback with reference-course-rate
feedforward, pitch-to-carriage feedback, and bounded thrust allocation. This
makes it an anticipatory feedback baseline, rather than a yaw controller that
only reacts after heading error appears. NMPC must not receive disturbance
information in advance either.

First screen reachability and tune the cascade on `depth-only`, `depth-reversal`,
and `turn-only`, then freeze those gains for the combined cases. If the turn-only
case remains poor, fix that baseline before interpreting any combined result.
Run the overlap sweep with matched initial conditions, noise seeds, and later
disturbance realizations for both controllers. Report failures and completion
rates separately; compute tracking error both over the full commanded duration
and, as a secondary measure, over portions completed by both methods. Report
axis-wise position error, peak deviation, heading/pitch response, yaw and thrust
saturation, carriage travel/rate, reference overlap, and computation deadlines.
The summary also reports RMSE and maximum position error over maneuver phases,
apart from the full-episode RMSE. A run can be classified as a tracking pass only
when `--success-tolerance` is explicitly supplied; the criterion checks completed
execution and maximum position error across maneuver and recovery phases. The tolerance must
come from the task requirement or pool clearance. Without it, `completed` means
only that the simulation reached its end. Measured host computation time is a
diagnostic; `--computation-latency` models a fixed, declared delay in the command
path so the simulation result does not depend on host scheduling jitter.

The core test is a controller-by-overlap interaction: does the difference
between NMPC and the cascade change between the separated and overlapping cases?
The single-axis tasks check that either method can handle each constituent
motion. The reversal tests pitch-direction changes. A follow-up robustness block
can add fixed, documented current, force pulses, and parameter errors, paired
across controllers. Do this only after nominal tracking is interpretable, and
never reveal a disturbance schedule to the controller.

One run per case is a debugging screen, not evidence of a controller effect.
Use `scripts/run_cascade_screen.py` to run the cascade across benchmark cases
and save trial records plus a summary CSV. Its default is one deterministic
seed; multiple seeds require nonzero sensor noise so they produce distinct
measurement realizations. Once another controller is implemented, run both
controllers with the same initial conditions and seed for each case, then
report paired trial differences with uncertainty. The episode, not each 50 Hz
sample, is the experimental unit. Five pool repeats per
controller may be a useful class-project demonstration, but would not by itself
establish a precise statistical result. Pool validation must use measured thrust,
carriage response, localization delay, and available clearance. Until those are
measured, all profile values and controller gains remain provisional.

## Amplitude pilot

The pilot requests 0.25 m and 0.50 m at fixed 8 s transitions. These are rounded
probes of roughly half and one provisional hull length (0.513 m from CAD), not
distances prescribed by the literature or verified in the pool. Run depth-only,
separated, and overlapping cases with the same actuator profile, reference
speed, and controller gains. Depth-only and overlapping cases start the depth
transition at the same time. In the separated case the transition starts
when the turn ends. Compare depth error in the transition and at its end,
overshoot during the subsequent hold, actual carriage motion, and motor
commands. A large excursion after the commanded transition can coexist with
poor tracking during it. Keep 0.12 m as a small-motion control.

```bash
.venv/bin/python scripts/run_cascade_screen.py --seeds 7 \
  --cases depth-only combined-separated combined-overlap \
  --depth-distance 0.25 --position-noise 0.005 --position-delay 0.08 \
  --command-delay 0.04 --computation-latency 0.02
```

The quintic reference peaks at `1.875 * depth_distance / depth_duration`.
At 8 s, the 0.25 and 0.50 m references peak at 0.059 and 0.117 m/s,
respectively. Both exceed the cascade's 0.04 m/s vertical speed command cap.
This is a configured controller limit, not an estimate of the plant's maximum
speed. At 16 s the 0.25 m reference peaks at 0.029 m/s, below the cap.

| Requested descent | Depth duration | Descent achieved by the deadline, isolated | Descent achieved by the deadline, with turn |
| ---: | ---: | ---: | ---: |
| 0.25 m | 8 s | 0.098 m | 0.106 m |
| 0.50 m | 8 s | 0.106 m | 0.114 m |
| 0.25 m | 16 s | 0.226 m | 0.243 m |
| 0.50 m | 16 s | 0.233 m | 0.258 m |

These are one-seed cascade results with the same noise and delays as the
small-motion sweep. The 16 s pilot retains the 8 s turn, with both starting at
14 s, so the turn overlaps only the first half of the descent. The pilot
supports using 0.25 m over 16 s as a candidate for controller development.
The 0.50 m task still falls well short at 16 s, including without a turn.
The results do not identify the physical vehicle's depth authority.
The run directories and vertical summaries are in
`outputs/depth_amplitude_pilot_20261112/` and
`outputs/depth_duration_pilot_20261112/`.

For the paired controller comparison, use the same descent shape and duration
with and without turn overlap, and evaluate the same-length hold after each
transition. Allow enough episode time for the separated case. Keep the
isolated descent as a control for insufficient vertical authority. Characterize
both directions, repeat selected conditions across seeds and plant profiles,
and set task tolerances before evaluating either controller. A continuous 3D
maneuver can then check whether the result generalizes beyond paired transitions.

## Small-motion duration sweep and limits

The initial sweep holds the 90-degree turn, 0.12 m depth change, forward speed,
controller gains, and actuator profile fixed. It uses matched turn and depth
durations of 8, 4, and 2 seconds with separated and fully overlapping profiles.
These durations are simulation design choices, not measured vehicle capability.
The sweep records each full trajectory and actuator log, including motor command
peaks and fractions of clipped surge, yaw, and carriage requests. A clipped rail
request is relative to the controller's reserved rail range, not necessarily a
physical end-stop impact. The first sweep uses one seed as a diagnostic; repeat
selected cases with multiple seeds and parameter variants before reporting effects.

The 2026-11-12 diagnostic used seed 7, position noise 0.005 m, 0.08 s
position delay, 0.04 s command delay, and 0.02 s fixed computation delay.
Each entry completed its 40 s simulation. RMSE and maximum error cover the
full episode. The peak is the largest absolute normalized motor command.

For example, run the 4 s pair with:

```bash
.venv/bin/python scripts/run_cascade_screen.py --seeds 7 \
  --cases combined-separated combined-overlap \
  --turn-duration 4 --depth-duration 4 --position-noise 0.005 \
  --position-delay 0.08 --command-delay 0.04 --computation-latency 0.02
```

| Duration (s) | Timing | Position RMSE (m) | Maximum error (m) | Peak motor command |
| ---: | --- | ---: | ---: | ---: |
| 8 | Separated | 0.0533 | 0.1368 | 0.528 |
| 8 | Overlapping | 0.0559 | 0.1443 | 0.539 |
| 4 | Separated | 0.0867 | 0.2362 | 0.763 |
| 4 | Overlapping | 0.0921 | 0.2548 | 0.780 |
| 2 | Separated | 0.1105 | 0.2893 | 0.964 |
| 2 | Overlapping | 0.1156 | 0.3121 | 0.983 |

No surge or yaw allocation clipping occurred in these six runs. The 2 s cases
come close to the normalized motor-command limit, and their larger errors make
them useful stress cases. These runs do not show a benefit of NMPC. Data and
per-run metadata are in `outputs/difficulty_sweep_20261112/`.

The U2 static force map interpolates two manufacturer endpoints, assumes no
thruster response delay, and does not establish a real PWM-to-force curve.
The rail is a force-limited servo proxy, not an identified stepper and lead screw.
Mass, inertia, buoyancy, centers, and BlueROV-derived hydrodynamic coefficients
remain provisional for this hull. External position, fused attitude, and rail
position are simulated observation channels whose physical availability and
timing need confirmation. Uniform current is supported; wall, surface, and tether
forces are omitted. Fixed simulated command and computation delays do not model
variable solver latency or a missed-deadline fallback. Hardware characterization
and held-out prediction tests are specified in `PRECONTROL_READINESS.md`.

The runner accepts `--controller-factory module:callable` for a second controller;
the factory must take the nominal vehicle configuration and return a fresh
controller. It writes a paired CSV with candidate minus cascade RMSE only when
both episodes complete. `--current X Y Z` and repeatable `--pulse START DURATION
FX FY FZ` configure identical disturbances for both controllers. An optional
`--plant-config` changes the simulated vehicle while the controllers retain the
nominal `--config`; choose compatible actuator and sensor interfaces and record
how each profile was constructed. These are controlled simulation assumptions,
not measurements of the physical robot. The runner does not implement NMPC.

## First screen with the frozen cascade

The initial six-case screen used seed 7 and the provisional Safe Plan profile.
The turn-only gains were selected in a same-seed pilot sweep, then held fixed
for this screen: 0.25 m look-ahead and yaw proportional gain 1.6 N m/rad. The
sweep reduced horizontal position RMSE during the 8 s turn from 17.4 cm with
the original gains to 8.6 cm, without yaw saturation in the tested candidates.
This is preliminary tuning on one trajectory and one seed, not a validated or
fair final comparison; freeze the gains before multi-seed controller
comparisons.

| Case | Reference overlap (s) | Position RMSE (cm) | Maximum error (cm) |
| --- | ---: | ---: | ---: |
| `depth-only` | 0.00 | 3.56 | 7.59 |
| `depth-reversal` | 0.00 | 3.78 | 8.27 |
| `turn-only` | 0.00 | 4.96 | 12.97 |
| `combined-separated` | 0.00 | 5.34 | 12.97 |
| `combined-partial` | 2.23 | 5.41 | 13.17 |
| `combined-overlap` | 3.25 | 5.59 | 14.48 |

Errors use the full 40 s episode, and all six runs completed. In this one seed,
combined-case RMSE rises slightly as reference overlap increases, but the change
is small and has no uncertainty estimate. This shows the cases are producing
different tracking demands; it does not establish a controller effect. Repeat
paired trials and inspect axis- and phase-wise errors, actuator activity, and
failures before drawing conclusions. Those preliminary runs are under
`outputs/trials/cascade_v4_*`; rerun them with the current source before using
their metadata or reporting them.

## Main simulation protocol

Use the four coordination cases to vary turn demand and carriage response
independently. Keep the forward-speed profile, turn duration, and absolute
depth profile fixed. Vary the heading excursion at a fixed turn duration.
In the overlap case, align the peaks of reference heading rate and depth rate.
In the separated case, the turn ends before the same depth profile starts,
with a configurable gap. The turn-only control uses the overlapping case's
horizontal path. Run the depth-only control once per delay, speed, and seed.

```bash
.venv/bin/python scripts/run_cascade_screen.py \
  --turn-angles 45 90 --turn-duration 8 --separation 4 \
  --depth-duration 16 --depth-distance 0.25 --rail-delays 0 0.5 1
```

These are initial simulation settings for screening. The angle sweep changes
the reference heading rate and curvature while preserving the depth profile.
Use actual thrust and yaw-moment traces to determine how much margin is used.
The gap separates reference rates, so verify the pitch and thrust traces for
residual effects and anticipatory motion.

`--rail-delays` inserts an extra transport delay on the carriage setpoint after
the shared command delay. It leaves the servo dynamics and thruster command
timing intact. A zero added delay still leaves the simulated carriage's finite
response in place. The controller factory receives the nominal vehicle config.
Set any nominal delay known to a predictor in that predictor's configuration,
then use held-out plant conditions to test its sensitivity to mismatch. The
delay sweep and `--plant-config` support different perturbations. Use the latter
to vary rail slew rate, servo response, or hydrodynamic coefficients separately.
Document the provenance and range of each parameter used in a paper.

The runner records angle, added carriage delay, speed, and seed with every
condition. Compare depth-phase RMSE alongside horizontal RMSE during the turn
and completion. Compare simple and dynamic NMPC on the same condition using
identical plant parameters, observation noise, and scoring windows.

## Supplemental pace sweep

The original 0.18 m/s runs are integration and tuning pilots. To study
maneuver pace, fix each spatial reference and vary its timing. If the nominal
horizontal speed changes from $v_0$ to $v$, use $p_v(t)=p_0((v/v_0)t)$.
This keeps turn geometry, depth excursion, and relative timing fixed. The
horizontal and vertical velocities and yaw rates scale together, and
accelerations scale with $(v/v_0)^2$. This probes the time available to prepare
pitch on the same maneuver. It does not estimate a speed-only effect at fixed
vertical and yaw rates. The overlap index in seconds also scales with duration,
so compare timing conditions within each speed or normalize it by duration when
comparing speeds.

For initial feasibility screening, use 0.12, 0.15, and 0.18 m/s with a nominal
0.25 m depth transition over 16 s at 0.18 m/s. These are provisional simulation
points within the cascade's 0.22 m/s speed-command cap. The depth displacement
is the smaller candidate from the amplitude pilot, which the cascade could
approach on an isolated transition at 16 s. Set the simulation test envelope
using parameter provenance and feasibility checks. A pool replication can
select conditions using measured thrust, carriage response, and available
clearance.
Use isolated depth and turning controls to distinguish a combined-maneuver
failure from inadequate authority or a reference that is already difficult in
one axis. A weak baseline on an isolated case does not establish a physical
feasibility bound. Before claiming that a case is physically infeasible, check
the estimated actuator envelope or obtain an offline feasible trajectory under
the same constraints.

```bash
.venv/bin/python scripts/run_cascade_screen.py \
  --cases depth-only turn-only combined-separated combined-overlap \
  --depth-distance 0.25 --depth-duration 16 --speeds 0.12 0.15 0.18
```

The runner saves speed and duration with each condition and pairs controllers
by case, speed, and seed. Duration overrides refer to the nominal trajectory
before retiming and apply to the primitive family. The helix and S-turn
families retain their own geometry and accept the same speed sweep. For a
visual check, pass `--speed` to `track`.

### Main result and ablation

- At each turn angle and added delay, compare the change in depth-phase RMSE
  from the separated maneuver to the overlapping maneuver for each controller.
  The difference of those changes between the two NMPC variants tests the
  value of the carriage predictor under overlap. Report horizontal turn error
  and completion alongside depth. Use the isolated cases to check performance
  on each primitive.
- Use an anticipatory cascade with the same reference and preview access as the
  practical baseline. Compare two NMPC predictors on the same plant to isolate
  the carriage model. Both should share mechanics, command and physical limits,
  cost, horizon, observations, and fitting data. The simpler predictor
  should represent finite carriage travel and slew. Evaluate the value of
  explicit lag and delay with a common simulated plant and held-out plant
  variants. Report each ablation even if its effect is small.
- Select rates and task tolerances using pilot or calibration runs before the
  final paired evaluation. Pair each controller on the same initial conditions,
  measurement realization, and plant. Report paired differences and
  uncertainty across trials, along with failure counts and deadline misses.
  Use carriage position, pitch, total thrust, and yaw moment traces to test
  whether the measured error is consistent with late pitch preparation or
  limited thrust allocation. Keep disturbances for selected follow-up cases.
- Use the helix with circle and straight-descent controls as a held-out
  continuous maneuver. The S-turn and depth reversal are an additional
  diagnostic for sign changes. Neither family is the source of the primary
  controller comparison. Bhat et al. already demonstrate a helical maneuver
  in SAM simulation, and the DeepLeng study tests a quarter helix using
  optimized references and time-varying LQR
  ([Bhat et al.](https://doi.org/10.1002/rob.22218),
  [Klett et al.](https://arxiv.org/abs/2406.09929)).

For six pages of technical content, allocate approximately one page to the
question and related work, two to the vehicle, prediction model and control
method, one to the experimental design, and two to results and limitations.
Prioritize one figure for the matched references, one figure for the overlap
effect across turn angles and carriage delays, and one representative actuator
trace with a table for completion and computation. Describe how the simulated
plant envelope and held-out variants were chosen. If a prototype is available,
a pool replication can test transfer of the effect. [Rambech et al.](https://arxiv.org/abs/2510.25479) already derive and
compare coupled moving-mass dynamics, and [Muto et al.](https://doi.org/10.1109/ICM62621.2025.10934859)
already use a moving mass with two steerable thrusters for pitch compensation.
The claim to test here is a measured coordination benefit with two fixed
thrusters and slow pitch actuation, and how much carriage-model fidelity it
requires.

## Literature references

- F. Repoulias and E. Papadopoulos, “Planar Trajectory Planning and Tracking
  Control Design for Underactuated AUVs,” *Ocean Engineering*, 34(11–12),
  1650–1667, 2007. DOI: 10.1016/j.oceaneng.2006.11.007.
- T. I. Fossen and K. Y. Pettersen, “On Uniform Semiglobal Exponential Stability
  of Proportional Line-of-Sight Guidance Laws,” *Automatica*, 50(11), 2912–2917,
  2014. DOI: 10.1016/j.automatica.2014.10.018.
- S. Bhat et al., “Nonlinear Model Predictive Control for Hydrobatics:
  Experiments with an Underactuated AUV,” *Journal of Field Robotics*, 40(7),
  1840–1859, 2023. DOI: 10.1002/rob.22218.
