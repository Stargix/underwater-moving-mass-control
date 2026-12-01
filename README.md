# Underwater moving-mass control

Simulation and experimental software for an underactuated underwater robot with
two independent horizontal thrusters and a longitudinal moving mass. The project
studies how to coordinate thrust and pitch during combined turns and depth changes.
The research plan compares nonlinear model predictive control with an anticipatory
cascade baseline, followed by selected pool experiments.

This branch of the project will also implement reinforcement learning methods to control the robot.

## Current status

The MuJoCo CPU simulator includes an articulated moving mass, marine loads,
thrusters, disturbances, observation proxies and trial logging. The team's ROV
profile is provisional. Its hydrodynamic coefficients and actuator responses
require identification on the assembled vehicle. Controllers and physical
validation remain to be developed.

The model, sources, assumptions and numerical checks are described in
[docs/RESEARCH_BASE.md](docs/RESEARCH_BASE.md),
[docs/THIBAULT_ROV_PROFILE.md](docs/THIBAULT_ROV_PROFILE.md) and
[docs/VALIDATION.md](docs/VALIDATION.md).

## Setup

Use Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).
From the repository root, install the project and development dependencies:

```bash
uv sync --extra dev --locked
```

The development environment used for this project is Ubuntu in WSL. On the
existing installation, `.tools/bin/uv` can be used in place of `uv`. The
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
