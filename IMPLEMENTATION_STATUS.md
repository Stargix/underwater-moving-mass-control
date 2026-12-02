# Implementation status

Updated 2026-11-12: the executable cascade benchmark now includes the original
isolated/overlap transitions plus one-revolution helix, matched circle and
straight-descent controls, and S-turn cases with planar, depth-only, aligned,
and 2 s offset down/up references. The new path families are available through
rov-sim track --case ... and scripts/run_cascade_screen.py. One-seed,
noise-and-delay cascade screens completed for all seven new cases; they are
execution/reachability screens, not controller evidence or physical validation.
The dimensions remain provisional. See docs/MANEUVER_BENCHMARK.md for the
pairing rationale and commands.


Updated 2026-11-11: added a profile preflight report, aligned the provisional
ROV's initial depth with the shared reference, corrected the pitch-dive rail
target to use the configured stroke, and added a scripted rail-only
characterization trace. Trial logs separate requested/delayed/clipped rail
targets from the slew-limited reference and simulated carriage position; the
open-loop smoke excitation respects the selected profile's travel. These
checks describe the model profile; they do not replace the still-open
electrical, sensing, and physical identification work in
`docs/PRECONTROL_READINESS.md`.

Updated 2026-10-17: complete CPU state snapshots, CPU/full-GPU-batch reset,
causal measurement proxies, smooth position references, private disturbances,
command delay and reproducible trial records are implemented. The seven-DOF
moving-mass oracle checks coupled accelerations, inertia and energy convergence.
See `docs/RESEARCH_BASE.md` for the API and experiment contract.

The pinned FinsSim source agrees on damping and added-mass Coriolis. Its
inverse-rotation helper has a documented norm-preservation discrepancy at
inclination; it is not copied into the simulator. Our rotation is independently
checked against SciPy. This does not assess its other backends or pool trials.

The NMPC predictors/optimizers, a complete Gym training task, cables and multiple
vehicles are still research work. The simulator is a numerically checked base;
physical validation requires measurements of the built robot.

The default model now has a source-backed BlueROV2 Heavy parameter profile, actual added-mass inertia/Coriolis terms, and the published T200 static/third-order dynamic model. The earlier synthetic drag coefficients and first-order motor approximation were replaced.

The CPU calls pinned, unmodified Fossen source. The numerical oracle integrates independent FRD/NED body-state equations using upstream m2c/gvect and SciPy DOP853. Tests compare six-dimensional accelerations, five-second trajectories and timestep convergence. A separate GPU port is compared to CPU for both the published reference and the two-motor moving-mass design; distinct actions are checked in different worlds.

See `docs/VALIDATION.md` and `outputs/validation_reference.json` for executed results. Source hashes, versions and licenses are in `docs/source_manifest.json`, `uv.lock` and `THIRD_PARTY_NOTICES.md`.

The two-motor/rail vehicle is explicitly a design variant on the reference hull. The future custom ROV still needs mass/geometry/actuator measurements and water-model identification. There is no trained RL policy or claim of experimentally validating that custom ROV.

Demo instructions are in README.md. The viewer provides Play/Restart and saves headless artifacts before opening the UI.
