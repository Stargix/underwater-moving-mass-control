# Underwater moving-mass control

Simulation and control software for an underwater vehicle with two fixed
horizontal thrusters and a longitudinal moving mass. The paper studies how
carriage lag prediction, controller tuning, and evaluation windows affect
tracking in simulation. The vehicle has not been validated in water.

## Paper and reproducibility

The predictor study, follow-up scripts, and derived result tables are described
in [PAPER_FOLLOWUP.md](PAPER_FOLLOWUP.md). These tables are not a complete
archive of original traces. For CAD integration, start a separate branch and
follow [docs/CAD_INTEGRATION.md](docs/CAD_INTEGRATION.md).

The manuscript refers to revision `4c985ab`. The main comparison covers four
reference trajectories, three carriage predictors, two simulated servo settings,
and ten noise seeds per condition. Audited summary tables are in `paper_data/`.
The release does not contain all raw traces needed to regenerate every figure,
and full paper campaigns have not been rerun from this checkout.

## Current status

The MuJoCo CPU simulator includes an articulated moving mass, marine loads,
thrusters, disturbances, observation proxies and trial logging. A causal
cascade baseline now has deterministic depth-only, depth-reversal, turn-only,
and combined turn/depth benchmark cases with a reference-rate overlap sweep. Its
course-rate feedforward and turn gains are pilot-tuned, not hardware-validated.
The team's ROV profile is provisional. Its hydrodynamic
coefficients, rail response, and thruster response require identification on
the assembled vehicle. Physical validation remains to be done.

The model, sources, assumptions and numerical checks are described in
[docs/RESEARCH_BASE.md](docs/RESEARCH_BASE.md),
[docs/THIBAULT_ROV_PROFILE.md](docs/THIBAULT_ROV_PROFILE.md) and
[docs/VALIDATION.md](docs/VALIDATION.md). The benchmark rationale and fixed
trajectory definitions are in [docs/MANEUVER_BENCHMARK.md](docs/MANEUVER_BENCHMARK.md).

## Setup

Use Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).
From the repository root, install the project and development dependencies:

```bash
uv sync --extra dev --locked
```

The development environment used for this project is Ubuntu in WSL. The
GPU backend requires a compatible CUDA environment and currently supports the
published T200 reference profile. The team's U2 profile uses the CPU backend.

## Run

Inspect the provisional vehicle configuration and its outstanding measurements:

```bash
uv run rov-sim preflight --config configs/thibault_rov_provisional.yaml
```

Open a scripted moving-mass demonstration in the browser:

```bash
uv run rov-sim demo --config configs/thibault_rov_provisional.yaml --backend cpu --scenario rail-characterization --viewer
```

Open `http://127.0.0.1:8080`. The demonstration runs for 24 seconds and saves
its trajectory under `outputs/`. For the combined pitch and thrust demonstration,
replace `rail-characterization` with `pitch-dive`.

Run the deterministic cascade benchmark. The default isolates depth change;
choose a case explicitly to test a turn or overlap:

```bash
uv run rov-sim track --config configs/thibault_rov_provisional.yaml
uv run rov-sim track --config configs/thibault_rov_provisional.yaml --case turn-only
uv run rov-sim track --config configs/thibault_rov_provisional.yaml --case helix --controller mpc --viewer
uv run rov-sim track --config configs/thibault_rov_provisional.yaml --case helix --controller slew_only_mpc --viewer
uv run rov-sim track --config configs/thibault_rov_provisional.yaml --case helix --controller calibrated_rail_mpc --viewer
uv run rov-sim track --config configs/thibault_rov_provisional.yaml --case helix --controller offline_slew_nmpc --viewer
uv run rov-sim track --config configs/thibault_rov_provisional.yaml --case helix --controller offline_adaptive_rail_mpc --viewer
uv run rov-sim track --config configs/thibault_rov_provisional.yaml --case combined-partial
uv run rov-sim track --config configs/thibault_rov_provisional.yaml --case depth-reversal
uv run rov-sim track --config configs/thibault_rov_provisional.yaml --case combined-reversal --seed 8 --position-noise 0.005 --position-delay 0.08 --command-delay 0.04
```

`--controller` accepts all registered controller factories in
`src/rov_mjlab/controllers`: cascade gain variants, MPC and NMPC rail-predictor
variants, adaptive/frozen rail MPC, and the horizon and weight sensitivity
factories. The rail-lag choices include zero lag (`slew_only_mpc`), a calibrated
0.175-second predictor (`calibrated_rail_mpc`), and the generic 0.25-second
predictor (`mpc`). Factories named `offline_*` use offline-study solver budgets
and may run slower than real time. See `uv run rov-sim track --help` for the
available factory names.

Replay a saved tracking trial or scripted demo from its output directory:

```bash
uv run rov-sim replay outputs/trials/<trial-directory>
uv run rov-sim replay outputs/<demo-directory>
```

Use `--fast` for playback at 100 frames per second, or `--port 8081` if port
8080 is already in use. The viewer includes playback controls and a frame slider.

To run all cases with the same seed set and save per-trial logs plus a summary
CSV, use `scripts/run_cascade_screen.py`. Supply nonzero sensor noise when seeds
should represent different measurement trials.
The runner also accepts a second controller factory through
`--controller-factory module:callable`, a different `--plant-config`, a uniform
`--current X Y Z`, and repeatable `--pulse START DURATION FX FY FZ` options.
Paired runs use the same conditions and save their differences in `paired.csv`.
The candidate controller must already be implemented; the runner does not
provide NMPC. See the benchmark documentation for the experiment contract.

Implemented cases cover isolated and combined turn/depth transitions, a descending helix with matched circle and straight-descent controls, and S-turn controls with aligned or offset depth reversals. Combined cases include
`combined-separated`, `combined-partial`, `combined-overlap`, and
`combined-reversal`. The `--position-noise`, `--attitude-noise`,
`--encoder-noise`, `--position-delay`, and `--command-delay` options allow
repeatable sensor and command conditions; defaults are ideal measurements and
zero delay. The combined
cases keep the same turn and depth profiles but shift their timing; results
include a normalized reference-rate overlap index. Each run creates a new
directory under `outputs/trials/` and records the exact case parameters. The numeric
profiles are repeatable simulation design points, not measured actuator
limits. See [docs/MANEUVER_BENCHMARK.md](docs/MANEUVER_BENCHMARK.md) before
interpreting tracking errors; this is not hardware validation.

To watch the recorded 3D trial in the browser, add `--viewer`:

```bash
uv run rov-sim track --config configs/thibault_rov_provisional.yaml --viewer
```

Playback starts at `http://127.0.0.1:8080`; add `--fast` to play at 100 frames
per second instead of real time.

## Verification

```bash
uv run pytest tests -q
uv run ruff check src tests
uv run rov-sim validate --backend cpu
```

The independent CPU validation command checks the published BlueROV2 reference
model. Physical validation of the team's vehicle requires measurements and pool
experiments. The planned measurements are listed in
[docs/PRECONTROL_READINESS.md](docs/PRECONTROL_READINESS.md).

## Repository layout

- `src/rov_mjlab/` contains the simulator, marine forces, visualisation and trial API.
- `configs/` contains vehicle and validation configurations.
- `tests/` contains numerical and software checks.
- `scripts/` contains development and experiment entry points.
- `docs/` records the research plan, model assumptions and source provenance.
- `references/finssim/` contains attributed upstream equations used in comparisons.

Third-party licenses and asset attribution are documented in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Reinforcement learning environment

Train a tabular Gym controller and save its final Q-table under
`outputs/controllers/`. The default filename includes the algorithm, episode
count, action granularity, learning rate, discount factor and epsilon schedule:

```bash
uv run python src/rov_gym_env/test_gym_env.py --algorithm q-learning
```

For the default training settings, this saves
`q-learning_ep20_granularity3_alpha0.3_gamma0.95_epsilon0.25_decay0.98_min0.02.npz`.
Use `--alpha`, `--gamma`, `--epsilon`, `--epsilon-decay`, and `--epsilon-min`
to vary training parameters. `--save-controller PATH` overrides the generated
filename. Run a saved greedy policy on a benchmark trajectory and open the
saved trial in the viewer:

```bash
uv run rov-sim track --config configs/thibault_rov_provisional.yaml --case depth-only --controller tabular-rl --controller-checkpoint outputs/controllers/q-learning_ep20_granularity3_alpha0.3_gamma0.95_epsilon0.25_decay0.98_min0.02.npz --viewer
```

`--case` accepts the same benchmark cases as other tracking controllers. The RL
adapter rebuilds the Gym observation from benchmark measurements and maps its
normalized motor and rail actions to the vehicle commands. It requires the
two-thruster moving-mass profile used for training; it is not compatible with
the default eight-thruster BlueROV2 profile.

The Gym reward uses only the current observation, current action, and previous
action. Each 3D position-error component is scaled by 0.04 m, along-track speed
error by 0.05 m/s, and wrapped heading error by 15 degrees; their squared
penalties are weighted by 1, 0.5, and 0.2. An action-change penalty has weight
0.01. Heading error is skipped when the target has negligible horizontal
velocity. The full trajectory is not needed to calculate this reward. The
tabular state now includes position error, rail position and velocity,
along-track speed error, heading error, and the previous action. Existing
checkpoints with the old state layout must be retrained.

To train with varied benchmark trajectories and experience replay:

```bash
uv run python src/rov_gym_env/train_benchmark_rl.py --episodes 20 --seed 7
```

Each episode samples a registered benchmark case and randomizes its speed and
applicable maneuver parameters within the default 20% range. The Q-learning
trainer stores transitions in a bounded replay buffer and samples batches for
off-policy updates. Use `--cases` to select benchmark types, `--variation` to
change the randomization range, and `--batch-size` / `--replay-capacity` to
adjust replay. A live figure shows per-episode reward and length, with the
selected algorithm and training settings in its title. Use `--plot-update-steps`
to adjust refresh frequency or `--no-plot` for a headless run. The saved
checkpoint filename records these settings and the training hyperparameters.

The same benchmark pipeline also supports a neural DQN model. It uses the same
observation, reward, action grid and randomized references, with a neural
Q-function, replay buffer and target network. Its MLP, replay sampling,
RMSprop optimizer, Huber loss and target-network updates follow the structure
of the CartPole DQL example in `src/rov_gym_env/references/CH9_DQL_CartPole.py`.
The previous ROV DQN implementation is archived as
`src/rov_gym_env/references/DQL_backup.py`. DQN training and inference use CUDA
when PyTorch detects a CUDA device, otherwise they fall back to CPU.

```bash
uv run python src/rov_gym_env/train_benchmark_rl.py --algorithm dqn --episodes 20 --seed 7
```

Run the saved DQN greedily in MuJoCo and generate a viewer-compatible trial:

```bash
uv run rov-sim track --config configs/thibault_rov_provisional.yaml --case depth-only --controller dqn-rl --controller-checkpoint outputs/controllers/dqn_all-benchmarks_ep20_granularity3_variation0.2_batch32_replay10000_seed7_lr0.001_hidden128_target250_gamma0.95_epsilon0.25_decay0.98_min0.02.npz --viewer
```

For a quick single-trajectory training and greedy-evaluation run, use
`uv run python src/rov_gym_env/test_gym_env.py --algorithm dqn`.
This script also plots live episode reward and length during training and
accepts `--plot-update-steps` and `--no-plot`.

To try a continuous-action policy, train PPO on a selected benchmark case:

```bash
uv run python src/rov_gym_env/train_ppo.py --case depth-only --total-timesteps 10000
```

The script saves a Stable-Baselines3 ZIP model under `outputs/controllers/`
and runs one deterministic Gym evaluation episode. It uses PPO's continuous
`[-1, 1]^3` action distribution for the two thrusters and normalized rail
target. A live figure updates with episode rewards and lengths during training;
its title displays the case and PPO parameters. Use `--plot-update-steps` to
change the refresh interval or `--no-plot` for a headless run. The saved model
can also run through the benchmark simulator and viewer. PPO training and
deployment automatically select CUDA when available, with CPU fallback:

```bash
uv run rov-sim track --config configs/thibault_rov_provisional.yaml --case depth-only --controller ppo-rl --controller-checkpoint outputs/controllers/ppo_depth-only_steps10000_lr0.0003_gamma0.99_seed0_nsteps512_batch64_cuda.zip --viewer
```

Use `--device cpu` if PPO's small MLP trains faster on the CPU; Stable-Baselines3
warns that this policy may not make efficient use of the GPU.