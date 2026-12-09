# Fixed-clock results for the paper

Working title **Sensitivity of Depth Tracking to Trim-Reference Slew in a Two-Thruster Underwater Vehicle**

## Positioning

This is a controlled simulation study of a specific actuation architecture. Two
fixed thrusters supply forward thrust and differential yaw, and a longitudinal
moving mass controls trim. The experiment leaves the depth reference, MPC,
rail travel and servo settings fixed and changes the slew limit applied to the
position reference sent to the carriage servo. The timed turn is a second
intervention. Include the depth-only and turn-only controls alongside the
combined maneuver. Frame the contribution around the comparison protocol and
the observed sensitivity in this architecture.

| Prior work | What it establishes | Relevance to this study |
|---|---|---|
| Leonard and Graver, 2001 | Models hydrodynamics and coupling between an underwater glider and an internal moving mass. | Establishes the pitch-actuation mechanism. [IEEE Journal of Oceanic Engineering](https://collaborate.princeton.edu/en/publications/model-based-feedback-control-of-autonomous-underwater-gliders/) |
| Lee and Chen, 2022 | Builds and tests a propeller-driven vehicle that uses two mass shifters to control pitch and yaw. | Close mechanical precedent. Here differential thrust provides yaw and a single longitudinal mass provides trim. [Machines](https://doi.org/10.3390/machines10050352) |
| Zang et al., 2021 | Derives a moving-mass speed constraint from the screw and motor and incorporates it into simulated glider pitch control. | Closest precedent for a rate constraint on moving-mass actuation. Their limit is hardware-derived. Our intervention varies the reference slew of a position servo in a provisional model. [Journal of Marine Science and Engineering](https://doi.org/10.3390/jmse9091013) |
| von Ellenrieder, 2019 | Formulates a trajectory-tracking law for marine vehicles with input magnitude and rate limits and evaluates an AUV in simulation. | Establishes the broader actuator-limit control problem. Our result concerns sensitivity under the same controller and a specific paired maneuver design. [Automatica](https://doi.org/10.1016/j.automatica.2019.04.018) |
| Bhat et al., 2023 | Pairs 3D trajectories with actuator histories in simulated hydrobatic maneuvers. The SAM vehicle has thrust vectoring, variable buoyancy and moving trim actuators, with experiments reported for selected maneuvers. | Closest presentation precedent. Use the actuation traces to explain the tracking result and the paired controls to identify what changed. Keep the hardware scope of the two studies explicit. [Journal of Field Robotics](https://doi.org/10.1002/rob.22218) |

## Results and interpretation

The 56 completed simulations consist of seven references, two plant settings,
and four paired position-noise realizations. Report the four observations
directly and use their min–max range to convey variability. They represent
repeated position-noise draws on the same model. The plant settings are 20 and
10 mm/s for slew of the carriage reference. The carriage is a force-limited
position-servo model. The simulated actual carriage position and velocity are
separate from its reference.

At 10 mm/s in the depth-only condition, the reference limiter alters the
stroke-clipped target on 37.3–49.3% of descent-window control steps. At 20 mm/s
the targets are unaltered by the rate limiter during the descent window. In the
four paired depth-only trials, the 10 mm/s reference first reaches 69.5 mm
1.48–2.64 s later. The delayed rise in pitch precedes the growth of depth error.
The plotted differences already exist before descent onset and the plants
start from their common reset at episode onset. Both eventually approach the
same travel limit. Peak depth error follows the main limiter activity and
the approach to the travel limit. The experiment changes the rate setting, so
the difference measures its closed-loop consequence, including the preceding
transient. It does not isolate the fraction of error caused by lag within
the 24–40 s window or the independent effect of the stroke limit.

The mean peak depth error for the isolated descent rises from 3.33 to 5.26 cm
when changing 20 to 10 mm/s. The paired increase is +1.93 cm with a range of
+0.43 to +3.02 cm. With the rail limit held fixed, adding the aligned turn
increases the peak by +0.41 cm at 20 mm/s and +0.34 cm at 10 mm/s.
All turn-only controls pass the full-episode test. At 10 mm/s the peak during
the descent window is identical with and without a later turn. The later
turn can still change the full-episode pass result because scoring continues.
The logged motor magnitude-saturation fraction is zero in all 56 trials.
The turn contrast therefore supplies no evidence of motor magnitude saturation.

## Captions

**Figure 1. Vehicle actuation.** Schematic of the simulated vehicle. Two
longitudinal fixed thrusters provide common thrust for surge and differential
thrust for yaw. The longitudinal carriage moves the 0.48 kg internal mass
through ±70 mm, shifting trim. The intervention sets the carriage reference
slew limit to 20 or 10 mm/s. The schematic represents the simulated
architecture and dimensions of interest.

**Figure 2. Fixed-clock benchmark.** Top-down reference tracks for the isolated
descent and three turn schedules. The depth reference descends 0.25 m
between 24 and 40 s in every descent condition. The 90° course change lasts 8 s
and starts at 12, 28 or 44 s. The original seven references use positive
course turns. A paired follow-up mirrors the aligned turn and its turn-only
control. Matched turn-only controls follow the respective
top-down track at constant depth. The shaded interval is the scoring window
for peak depth error. The standalone protocol figure shows the same
intervention with the vertical reference plotted as a rate.

**Figure 3. Carriage reference slew and depth tracking in the isolated and
aligned-turn descents.** Traces show the mean and pointwise min–max over seeds
201–204. The dotted curves in (a, b) show the mean rail reference after
clipping and slew limiting. The gray horizontal line marks 70 mm of forward
reference travel. Panels (c, d) show the absolute difference between the
stroke-clipped target and the reference after the slew limiter at each tick.
Panels (e, f) show simulated pitch. Panels (g, h) show signed depth error
(actual depth minus reference depth), with the vertical corridor at ±5 cm.
Light gray marks the descent and dark gray marks the aligned turn.

**Figure 4. Paired peak depth error.** Panel (a) joins the two plant settings
for the same maneuver and noise realization. The dotted line marks the 5 cm
vertical corridor threshold. Each point is the maximum absolute error in the
descent window. Panel (b) shows the change from adding each turn to the
isolated descent at fixed rail slew. Diamonds show the change from reducing
the rail slew during isolated descent. Horizontal segments indicate paired
means.

**Table 1. Tracking with fixed depth timing.** Values are mean peak absolute
depth errors over 24–40 s. The paired change is 10 minus 20 mm/s, reported as
mean [min, max]. Full-episode pass counts include horizontal, vertical and
along-track corridor and gate checks. Turn-only trials provide complementary
full-episode counts.

**Supplementary figure. Selected helix.** The independently prescribed 1.5
reference descends about 16 cm with a 0.78 m core radius and a total 360-degree
heading change, including its smooth transitions. At 0.18 m/s, eight paired
noise seeds complete under each of the nominal and slow-reference plants. The
99%-progress completion gate and 5 cm lateral / 4 cm vertical corridor are
different from the fixed-clock full-episode tracking criteria. Each actual
plant is initialized at its own level-cruise trim. The CUDA controller retains
the nominal model. The selected reference was chosen after viewing geometric
candidates and is evaluated as a supplementary case.

The selected helix has mean time-sampled lateral and vertical RMSE 0.649 and
0.398 cm at nominal slew and 0.653 and 0.432 cm at slow slew. Largest peak
lateral and vertical errors through the first completion gate are 3.87 and
2.56 cm at nominal slew and 3.85 and 3.17 cm at slow slew. All 16 pass that
gate and stay within the geometric corridor up to it. The visualized trace
extends beyond this gate and the scoring window is explicit in the results.
These numerical results refer to the selected helix, not the earlier helix
and not the withdrawn 14.9% speed claim.

## Reproduce the figures

From the repository root, using the recorded outputs and frozen source:

    PYTHONPATH=outputs/paper-option-1/evaluation-source/src \
      .venv/bin/python scripts/plot_fixed_clock_paper.py --output outputs/fixed-clock-paper-v2

Generate the vehicle, benchmark and supplementary introductory figures with:

    PYTHONPATH=outputs/paper-option-1/evaluation-source/src       .venv/bin/python scripts/plot_paper_benchmark_intro.py --output outputs/fixed-clock-paper-v2

For the full 3D reference figures, including the original spatial suite:

    PYTHONPATH=outputs/paper-option-1/evaluation-source/src       .venv/bin/python scripts/plot_benchmark_3d_atlas.py --output outputs/fixed-clock-paper-v2

The paper atlas shows all seven fixed-clock references on common axes, followed
by the S-dive and prescribed helix on their own axes. The original atlas shows
the 14 reference definitions from the spatial suite, including the spatial S,
its mirror and its time-warped variant. Points are spaced 10 s apart in each
archived reference clock. The dotted line is the horizontal projection at the
initial depth. In the prescribed helix panel the dashed entry and dash-dotted
exit surround the solid one-turn segment. All tick values are in metres and the display exaggerates the
vertical axis by a factor of eight. The atlases show reference geometry.

The results plotting script checks cohort identity, controller settings, reference metadata
and equality of physical plant parameters other than carriage reference
slew. It verifies the mechanism traces against the logged rail reference
and phase peak metric. Outputs include vector PDFs, PNG previews, a Markdown
and LaTeX table (booktabs), and per-trial CSVs. Use fixed-clock evidence in
the main results. The corrected S and the prescribed helix can illustrate
spatial tracking as support under their own protocol. Their speed schedules
coincide at the configured ceiling.

## Selected helix reproduction

    OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/run_selected_helix.py --output outputs/selected-helix-v1
    .venv/bin/python scripts/analyze_selected_helix.py

The first command creates a fresh output and does not resume partially
completed batches. The selected reference is archived in
`outputs/helix-slope-rotations/helix_1_5_rot0.npz`. The analysis uses ordered
horizontal projection, stops scoring at the first 99%-progress valid finish,
and reports continuous corridor pass separately from reaching that gate.

## Mirrored-turn follow-up

Sixteen additional simulations mirror the aligned 90-degree turn and its
turn-only control, for the same two plants and seeds 201 204. Compared with
the matched depth-only control, mean increases in peak depth error are
0.414 cm for the original turn and 0.422 cm for the mirrored turn at 20 mm/s.
At 10 mm/s they are 0.340 and 0.346 cm. Mirrored aligned full-episode passes
are 4/4 and 1/4, and mirrored turn-only passes are 4/4 at both rates.
These are descriptive results for four paired noise realizations.

    PYTHONPATH=outputs/paper-option-1/evaluation-source/src OPENBLAS_NUM_THREADS=1       .venv/bin/python scripts/run_fixed_clock_mirrored.py
    .venv/bin/python scripts/analyze_fixed_clock_mirrored.py

Use `outputs/mirrored-analysis-v1/paired.csv` and
`outputs/mirrored-analysis-v1/mirrored_pairs.pdf` for the individual pairs.
The same nominal controller is used across plant configurations.
