# Spatial maneuver evaluation

This benchmark evaluates timed 3D reference tracking for the provisional
two-thruster, moving-mass vehicle. Position references are specified in world
coordinates. Controller factories receive the nominal vehicle and the same
reference and observations. Every trial creates a fresh controller and plant.

The five factorial cases use identical horizontal trajectories and vary the
timing of the depth change. Turn and depth durations are independent. Positive
depth distance requests descent and negative distance requests ascent. The
direction option changes the sign of the turn. The suite also includes isolated
turns and depth changes, a depth reversal, a three-dimensional S, its mirror, a
time-warped S following the same path, and a helix with smooth rate transitions.

For a small paired run, choose a fresh output directory:

```bash
.venv/bin/python scripts/run_spatial_benchmark.py \
  --controller rov_mjlab.controllers:CascadeController \
  --controller rov_mjlab.controllers.mpc:slew_only_mpc \
  --cases aligned depth_first turn_first \
  --plant-config configs/thibault_rov_provisional.yaml \
  --plant-config configs/charlie_sensitivity_slow_rail.yaml \
  --turn-durations 8 --depth-durations 16 --directions -1 1 \
  --position-noise 0.005 --seeds 7 8 \
  --output outputs/spatial-study
.venv/bin/python scripts/analyze_spatial_benchmark.py outputs/spatial-study
```

Plot a pair of trials with matching references using their individual
directories:

```bash
.venv/bin/python scripts/plot_spatial_trial.py \
  outputs/spatial-study/aligned_turn8_depth16_dir1/plant_0/7/0 \
  outputs/spatial-study/aligned_turn8_depth16_dir1/plant_0/7/1 \
  --output outputs/spatial-study/aligned-pair.png
```

Add other durations to obtain a grid. Run descent and ascent in separately
named output directories using positive and negative `--depth-distance`.
Include a constant current through `--current X Y Z` and a force pulse through
`--pulse START DURATION FX FY FZ`. These disturbances are hidden from the
controller. The position noise, sensor delay, fixed command delay and assumed
computation latency are explicitly configured. Measured wall-clock latency is
reported separately and does not affect the simulated command path.
For comparable latency measurements set `OPENBLAS_NUM_THREADS=1` and
`OMP_NUM_THREADS=1` before starting the process, and record the machine.

The two sensitivity configurations are illustrative model variations, not
hardware measurements. A slow rail changes reference slew and maximum servo
force. Weak thrusters reduce both forward and reverse force by 20 percent.
The controller retains its nominal configuration. Other plant profiles may
be passed as repeated `--plant-config` arguments.

`--random-plant-seeds 101 102` adds reproducible synthetic nominal-model
variants. Each seed independently scales translational drag and thrust by
0.8–1.2, rail slew and force by 0.8–1.2, and displaced volume by 0.98–1.02.
These ranges test sensitivity and are not estimates of physical uncertainty.
The sampled parameters are recorded in each trial's metadata. Reserve distinct
plant seeds for development and confirmation. Sensor seeds are separate.

Each trial records the full state, observations, requested and applied
commands, diagnostics, timings, source hash and configuration. The summary
includes phase errors, continuous corridor success, temporal gate crossings,
rail travel and limits, motor commands, and pulse recovery. A gate is crossed
when the vehicle crosses the plane perpendicular to the reference course at
the end of a phase, within the configurable time window and spatial
tolerances. A failure or incomplete run counts as unsuccessful. Pulse recovery
requires remaining within the corridor for one second after a pulse.

The analysis groups success by plant, case and controller, computes paired
differences for two controllers using the same plant and seed, and produces
success-rate and rate-grid plots. An empty grid cell means no trial was
performed. The rate-grid labels use the peak rate of each quintic reference.
Each plant remains a separate stratum, so repeated sensor seeds do not imply
independent vehicle models. Success rates include Wilson 95 percent intervals
for independent trials. Repeating a deterministic episode with different
seed values does not make those outcomes independent.

The system has not been identified or validated on a physical Charlie.
Sensitivities and tolerances are experimental design choices. A successful
simulation demonstrates a feasible execution in that simulation. A failure
does not prove physical infeasibility. Gains and comparison settings require
selection on development cases and freezing before reserved tests.
