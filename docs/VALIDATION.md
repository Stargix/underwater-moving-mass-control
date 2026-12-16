# Verification record

## Research base, 2026-10-17

Executed in Ubuntu-24.04 WSL on RTX 5070 Laptop GPU:

- Complete current suite: **58 passed in 237.28 s**. Report:
  `outputs/research_base_tests.xml`.
- Both validation CLIs passed. Independent five-second reference error:
  0.000828235 m position / 0.0505682 degrees attitude at 2 ms, halving at 1 ms.
  Thirty-two-world GPU/CPU comparison: 0.00000512062 m / 0.000481668 degrees.
  Ruff checks and formatting passed for all 31 checked source/test/smoke files.
- Twelve randomized seven-DOF accelerations and wet kinetic matrices agree with
  the independent body/rail Lagrangian equations at the declared numerical tolerance.
- Ideal coupled kinetic-energy relative drift over one second:
  0.00094717544 at 2 ms, 0.00047324572 at 1 ms; approximately first-order convergence.
- CPU snapshot replay includes hidden motor/rail memory and is bit-exact in its regression.
- GPU checks cover both vehicle profiles, separate actions, rail reversal,
  constant current, a finite-duration push, telemetry and full-batch reset.
- Causal measurement rates/latency/velocity, seeded noise, command delay, private
  perturbations, reference derivatives, failure retention and saved metadata pass.
- Actual pinned FinsSim damping/Coriolis comparisons pass. A separate regression
  documents the inverse-rotation helper's norm-preservation discrepancy at roll;
  it must not be interpreted as validating that upstream hydrostatic rotation.
  Our quaternion rotation agrees with SciPy at the tested inclinations.
- Twelve-second research-interface smoke run completed with sensor/command
  latency, noise, current, pulse and all three physical action channels. Its
  scripted input is not a tracking controller, so its tracking error is not a result.

These are numerical and software checks. Published parameters remain reference
values; no measurements or physical validation of the custom hull are claimed.

## Earlier verification records

The corrected implementation uses a different model from the initial synthetic prototype. Old output directories are retained as historical runs, not validation of the current dynamics.

Commands used for current reproduction:

```bash
.tools/bin/uv run pytest tests -q
.tools/bin/uv run ruff check src tests
.tools/bin/uv run rov-sim validate --backend cpu
.tools/bin/uv run rov-sim validate --backend gpu
```

The CPU oracle uses the pinned upstream PVS equations in FRD/NED, without calling the MuJoCo hydrodynamic adapter. Tests compare random six-component accelerations (including attitudes/currents), wet-inertia acceleration against an analytic result, the T200 transfer function against SciPy, and a 5-second coupled trajectory at two timesteps. GPU tests compare both profiles over 5 seconds and verify separate actions in separate worlds.

Detailed trajectory errors are written to `outputs/validation_reference.json`. Numerical reproduction is distinct from experimental validation: no pool measurements of the proposed custom ROV have been made here. Published added mass is empirically estimated, while damping and actuator identification were compared with experiments by the original authors.

Executed on 2026-10-08 in Ubuntu-24.04 WSL, RTX 5070 Laptop GPU:

- Full suite: **17 passed** (80.28 s); Ruff passed.
- Independent 5 s reference at dt=0.002 s: 0.000828235 m position error, 0.0505682 degrees attitude error, 0.0000607971 m/s linear velocity error, 0.0000951049 rad/s angular velocity error.
- At dt=0.001 s: 0.000414142 m position error, 0.0252876 degrees attitude error. Position/orientation errors halve, as expected for this integration order.
- 32 GPU environments vs CPU, 5 s motor-driven forward/turn test: 0.00000512062 m position error, 0.000481671 degrees attitude error; passed.
- The 8 s two-motor moving-mass scenario completed and wrote CSV/JSON/plot artifacts. Its rail/controller parameters remain candidate design values; this is a dynamics demonstration rather than a hardware-validation result.

## Extended visual showcase (2026-10-08)

After changing the candidate slider to 0.70 kg and ±0.18 m:

- Existing articulated-mass/gravity/recentering regression: 1 passed, 13 deselected (4.16 s).
- New source-mesh, actuator-limit and two-cycle showcase tests: 3 passed (110.55 s).
- Camera regression and fast visual/command tests after the camera fix: 3 passed, 1 deselected.
- Updated two-motor CPU/GPU rollout and independent-environment regression: 2 passed,
  1 deselected (38.67 s).
- Local Chrome/WebGL browser smoke test: connected, no JavaScript page errors, changing
  phase/telemetry; actual screenshots inspected and camera framing fixed. Screenshot software
  rendering is a test-browser setting, not a change to the user's browser or physics backend.
- 240 s nominal CPU rollout: depth 3.000–4.167 m; pitch −45.30° to +45.43°;
  physical slider approximately −0.18029 to +0.18030 m (small soft-limit compliance).
- Genuine reverse propulsion and opposite-sign motor forces occur; upward and downward motion
  both occur. No physical reset, pose overwrite, hidden lift, changing current or external push.
- Outputs: `outputs/20261008T135321Z_showcase/` (CSV, resolved config, JSON and trajectory plot).

These checks demonstrate internal consistency and nominal playback only. They do not validate
the custom hull or establish a research result for the illustrative feedback controller.

## Provisional hardware profile added 2026-11-11

`configs/thibault_rov_provisional.yaml` and the CPU's static U2 force-map option
were added after the recorded validation runs above. No new tests or hardware
validation are claimed for this profile. The published numerical oracle only
covers `bluerov2_reference.yaml`. Subsequent GPU tests also compare the U2
profile against CPU, including batched distinct commands and rail motion.
- After correcting the rail controller to PD plus joint-only gravity feedforward, the four affected checks were repeated: moving-mass position/recentering, both CPU/GPU profiles, and independent batched actions. **4 passed** (64.61 s). The unchanged reference numerical results above remain applicable.

The GPU CLI report is retained in `outputs/validation_gpu.json`. The old throughput figures referred to the retired simplified dynamics and should not be quoted for this model.

## Viewer jitter correction (2026-10-08)

- Root cause in the presentation layer: ROV poses at 50 Hz versus separately repositioned
  browser cameras at 10 Hz, plus excessive CAD/shadow rendering overhead.
- Follow mode now changes a floating render origin in the same atomic scene update as the ROV.
  Camera position/target is sent only on connection or an explicit Reframe/Restart action.
  Mouse orbit/zoom therefore does not fight continuous server camera commands.
- Physics/controller files and physical coordinate logs were not changed in this repair.
- Mesh size: 221,104 -> 15,276 display triangles. Original manufacturer source retained;
  the derived LOD and CC-BY-SA attribution are recorded in the source manifest.
- Fast source/command/camera/render-origin regressions: **4 passed**, 1 slow test deselected.
- Browser instrumentation, before: maximum observed ROV-center screen jump about 40.45 px
  in a 6 s software-rendered sample.
- Browser instrumentation, after: zero ROV-center screen displacement with follow enabled,
  zero camera displacement, nonzero changing ROV attitude, and no page errors. Both software
  and default browser rendering were checked. The default-rendering check collected 1,418
  animation-frame samples in about 6 s; this is not a physics-rate or RL-throughput metric.
- Development test and measurements: `scripts/check_jitter.cjs`,
  `outputs/jitter_before.json`, `outputs/jitter_after.json` in the Windows staging workspace.

This regression specifically checks camera-induced translational jitter. Real pitch transients
from the moving mass are preserved, not artificially smoothed out of the simulation.

The viewer now uses only the open, opaque frame, the T200 motors, and the moving weight with its
guide. The transparent tube, float shapes, windows and illustrative internal blocks were removed
because they changed appearance across camera angles. The shell opacity control and floating
weight label were removed with those visuals.
