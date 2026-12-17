from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import mujoco
import numpy as np

from . import __version__
from .experiments import TrialCfg, grid_aligned_duration, run_trial, save_trial
from .logging import save_run
from .model import write_xml
from .params import load_config, resolved_config
from .readiness import preflight_report
from .references import MANEUVER_BENCHMARK_CASES, RetimedManeuver, make_maneuver_benchmark
from .scenarios import SCENARIOS, scenario_command
from .sensors import SensorCfg
from .sim.cpu_backend import CpuROV

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "bluerov2_reference.yaml"
TRACK_CONTROLLERS = (
    "cascade", "tabular-rl", "dqn-rl", "ppo-rl", "cascade_vertical_006", "cascade_vertical_008", "cascade_full_rail",
    "cascade_full_rail_preview_15", "cascade_full_rail_preview_30", "mpc",
    "slew_only_mpc", "calibrated_rail_mpc", "offline_slew_mpc",
    "offline_calibrated_mpc", "offline_generic_rail_mpc", "nmpc",
    "slew_only_nmpc", "calibrated_rail_nmpc", "offline_slew_nmpc",
    "offline_calibrated_nmpc", "offline_adaptive_rail_mpc",
    "offline_frozen_rail_mpc", "zero_h8", "generic_h8", "calibrated_h8",
    "zero_h12", "generic_h12", "calibrated_h12", "calibrated_shared_weights",
    "calibrated_vertical_x2", "calibrated_rail_effort_half",
    "calibrated_vertical_x2_rail_effort_half",
    *(f"{predictor}__{case}__h{horizon}"
      for predictor in ("zero", "calibrated")
      for case in ("shared", "vertical_x2", "rail_half", "both")
      for horizon in (10, 12)),
)


def _config(path: str | None):
    cfg_path = Path(path).resolve() if path else DEFAULT_CONFIG
    return cfg_path, load_config(cfg_path)


def doctor(args: argparse.Namespace) -> int:
    report = {
        "project_version": __version__,
        "python": sys.version,
        "platform": platform.platform(),
        "mujoco": mujoco.__version__,
        "cuda_requested": args.gpu,
        "packages": {},
    }
    for name in ("mujoco-warp", "warp-lang", "mjlab", "viser", "numpy"):
        try:
            report["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["packages"][name] = "not installed"
    if args.gpu:
        try:
            import mujoco_warp as mjw
            import warp as wp

            model = mujoco.MjModel.from_xml_string(
                '<mujoco><worldbody><body><freejoint/><geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>'
            )
            wp.init()
            with wp.ScopedDevice("cuda:0"):
                wm = mjw.put_model(model)
                wd = mjw.make_data(model, nworld=2)
                mjw.step(wm, wd)
                wp.synchronize()
                report["gpu_kernel"] = "passed"
                report["gpu_device"] = str(wp.get_device("cuda:0"))
        except Exception as exc:  # noqa: BLE001 - report optional GPU diagnostics verbatim.
            report["gpu_kernel"] = f"FAILED: {type(exc).__name__}: {exc}"
            print(json.dumps(report, indent=2))
            return 1
    print(json.dumps(report, indent=2))
    return 0


def simulate(scenario: str, duration: float, cfg_path: Path, cfg, realtime: bool = False):
    return simulate_backend(scenario, duration, cfg_path, cfg, "cpu", realtime)


def simulate_backend(
    scenario: str, duration: float, cfg_path: Path, cfg, backend: str, realtime: bool = False
):
    if backend == "gpu":
        from .sim.mjlab_backend import MjWarpROV

        sim = MjWarpROV(cfg, num_envs=1)
    else:
        sim = CpuROV(cfg)
    states = []
    count = int(np.ceil(duration * cfg.control_hz))
    start = time.perf_counter()
    for _ in range(count):
        command = scenario_command(scenario, sim.time, cfg, sim.state())
        sim.step(command)
        state = sim.state()
        state.update(
            action_left=command.left,
            action_right=command.right,
            rail_command_m=command.rail_position,
            current_world_m_s=np.asarray(
                cfg.current if command.current_world_m_s is None else command.current_world_m_s
            ),
            push_world_n=np.asarray(command.push_world_n),
        )
        states.append(state)
        if realtime:
            deadline = start + sim.time
            time.sleep(max(0.0, deadline - time.perf_counter()))
    return sim, states


def demo(args: argparse.Namespace) -> int:
    cfg_path, cfg = _config(args.config)
    if args.scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    duration = args.duration
    if duration is None:
        duration = {
            "pitch-dive": 14.0,
            "rail-characterization": 24.0,
        }.get(args.scenario, 8.0)
    if args.backend == "gpu":
        from .sim.mjlab_backend import MjWarpROV

        sim = MjWarpROV(cfg, num_envs=1)
    else:
        sim = CpuROV(cfg)
    out_root = Path(args.output).resolve() if args.output else ROOT / "outputs"
    out_root.mkdir(parents=True, exist_ok=True)
    xml_path = out_root / f"{cfg_path.stem}_compiled_source.xml"
    write_xml(cfg, str(xml_path))
    _, states = simulate_backend(
        args.scenario, duration, cfg_path, cfg, args.backend, args.realtime
    )
    out = save_run(
        out_root,
        args.scenario,
        cfg_path,
        states,
        {
            "backend": "mujoco_cpu" if args.backend == "cpu" else "mujoco_warp_cuda",
            "mujoco_version": mujoco.__version__,
            "timestep_s": cfg.timestep,
            "control_hz": cfg.control_hz,
            "seed": cfg.seed,
            "provenance": cfg.provenance,
            "added_mass_model": cfg.added_mass_model,
            "claim": (
                "published reference-model reproduction"
                if cfg.provenance.get("status") == "published_vehicle_reference"
                else "provisional design-profile run; custom vehicle parameters are not calibrated"
            ),
        },
    )
    print(f"Saved run: {out}")
    if args.viewer:
        from .viewer import run_viewer

        run_viewer(sim, cfg, args.scenario, duration, not args.fast, args.port)
    return 0


def validate(args: argparse.Namespace) -> int:
    _cfg_path, cfg = _config(args.config)
    if args.backend == "gpu":
        from .sim.mjlab_backend import MjWarpROV

        gpu = MjWarpROV(cfg, num_envs=32)
        cpu = CpuROV(cfg)
        for _ in range(round(5.0 * cfg.control_hz)):
            cmd = scenario_command("forward-turn", cpu.time, cfg)
            cpu.step(cmd)
            gpu.step(cmd)
        gpu_state = gpu.state(0)
        position_error = float(np.linalg.norm(cpu.position - gpu_state["position_world_m"]))
        from .frames import quaternion_angle_error

        attitude_error = float(
            np.rad2deg(quaternion_angle_error(cpu.quaternion, gpu_state["quaternion_wxyz"]))
        )
        report = {
            "backend": "mujoco_warp_cuda",
            "num_envs": gpu.num_envs,
            "device": gpu.device,
            "duration_s": 5.0,
            "position_error_cpu_gpu_m": position_error,
            "attitude_error_cpu_gpu_deg": attitude_error,
            "pass": bool(position_error < 0.01 and attitude_error < 0.5),
        }
        out = ROOT / "outputs" / "validation_gpu.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0 if report["pass"] else 1
    if cfg.provenance.get("status") != "published_vehicle_reference":
        raise ValueError(
            "The independent CPU validation oracle covers only the published "
            "BlueROV2 reference profile, not custom design profiles"
        )
    from .validation import reference_report

    report = reference_report(cfg)
    out = ROOT / "outputs" / "validation_reference.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


def preflight(args: argparse.Namespace) -> int:
    cfg_path, cfg = _config(args.config)
    report = preflight_report(cfg, resolved_config(cfg_path))
    print(json.dumps(report, indent=2))
    return 0


def _make_track_controller(name: str, vehicle, checkpoint: Path | None = None):
    """Create one registered controller or controller-study variant."""
    if name == "ppo-rl":
        if checkpoint is None:
            raise ValueError("--controller-checkpoint is required for ppo-rl")
        from stable_baselines3 import PPO

        from .controllers.tabular_rl import TabularRLController

        return TabularRLController(PPO.load(checkpoint, device="auto"), vehicle, checkpoint)
    if name in {"tabular-rl", "dqn-rl"}:
        if checkpoint is None:
            raise ValueError(f"--controller-checkpoint is required for {name}")
        from rov_gym_env.controllers import load_controller

        from .controllers.tabular_rl import TabularRLController

        return TabularRLController(load_controller(checkpoint), vehicle, checkpoint)
    if checkpoint is not None:
        raise ValueError("--controller-checkpoint can only be used with an RL controller")

    from .controllers import (
        adaptive_rail,
        cascade,
        independent_tuning,
        mpc,
        nmpc,
        rail_horizon_sensitivity,
        weight_sensitivity,
    )

    factories = {
        "cascade": cascade.CascadeController,
        "cascade_vertical_006": cascade.cascade_vertical_006,
        "cascade_vertical_008": cascade.cascade_vertical_008,
        "cascade_full_rail": cascade.cascade_full_rail,
        "cascade_full_rail_preview_15": cascade.cascade_full_rail_preview_15,
        "cascade_full_rail_preview_30": cascade.cascade_full_rail_preview_30,
        "mpc": mpc.MPCController,
        "slew_only_mpc": mpc.slew_only_mpc,
        "calibrated_rail_mpc": mpc.calibrated_rail_mpc,
        "offline_slew_mpc": mpc.offline_slew_mpc,
        "offline_calibrated_mpc": mpc.offline_calibrated_mpc,
        "offline_generic_rail_mpc": mpc.offline_generic_rail_mpc,
        "nmpc": nmpc.NonlinearMPCController,
        "slew_only_nmpc": nmpc.slew_only_nmpc,
        "calibrated_rail_nmpc": nmpc.calibrated_rail_nmpc,
        "offline_slew_nmpc": nmpc.offline_slew_nmpc,
        "offline_calibrated_nmpc": nmpc.offline_calibrated_nmpc,
        "offline_adaptive_rail_mpc": adaptive_rail.offline_adaptive_rail_mpc,
        "offline_frozen_rail_mpc": adaptive_rail.offline_frozen_rail_mpc,
        "zero_h8": rail_horizon_sensitivity.zero_h8,
        "generic_h8": rail_horizon_sensitivity.generic_h8,
        "calibrated_h8": rail_horizon_sensitivity.calibrated_h8,
        "zero_h12": rail_horizon_sensitivity.zero_h12,
        "generic_h12": rail_horizon_sensitivity.generic_h12,
        "calibrated_h12": rail_horizon_sensitivity.calibrated_h12,
        "calibrated_shared_weights": weight_sensitivity.calibrated_shared_weights,
        "calibrated_vertical_x2": weight_sensitivity.calibrated_vertical_x2,
        "calibrated_rail_effort_half": weight_sensitivity.calibrated_rail_effort_half,
        "calibrated_vertical_x2_rail_effort_half":
            weight_sensitivity.calibrated_vertical_x2_rail_effort_half,
    }
    if name not in factories and "__" in name:
        factories[name] = getattr(independent_tuning, name)
    if name not in factories:
        raise ValueError(f"Unknown tracking controller {name!r}")
    return factories[name](vehicle)


def replay(args: argparse.Namespace) -> int:
    """Play a saved tracking trial or scripted demo from its output directory."""
    from .replay import load_recording
    from .viewer import run_trial_viewer

    trial = load_recording(args.recording)
    run_trial_viewer(trial, realtime=not args.fast, port=args.port)
    return 0


def track(args: argparse.Namespace) -> int:
    """Run a deterministic maneuver-benchmark case with a selected controller."""
    _cfg_path, cfg = _config(args.config)
    reference = make_maneuver_benchmark(args.case, tuple(cfg.initial_position))
    if args.speed is not None:
        reference = RetimedManeuver(reference, args.speed)
    duration = args.duration
    if duration is None:
        duration = grid_aligned_duration(reference.duration_s, cfg.control_hz)
    controller = _make_track_controller(
        args.controller, cfg, args.controller_checkpoint
    )
    controller_name = (
        "cascade_maneuver_benchmark_v5" if args.controller == "cascade" else args.controller
    )
    trial = run_trial(
        cfg,
        TrialCfg(
            duration_s=duration,
            seed=args.seed,
            sensors=SensorCfg(
                position_delay_s=args.position_delay,
                position_std_m=args.position_noise,
                attitude_std_rad=args.attitude_noise,
                encoder_std_m=args.encoder_noise,
            ),
            command_delay_s=args.command_delay,
            computation_latency_s=args.computation_latency,
            tracking_tolerance_m=args.success_tolerance,
        ),
        reference,
        controller,
        controller_name=controller_name,
    )
    output = (
        Path(args.output).resolve()
        if args.output
        else ROOT / "outputs" / "trials" /
        datetime.now(UTC).strftime(f"{args.controller}_{args.case}_%Y%m%dT%H%M%S_%fZ")
    )
    save_trial(trial, output)
    print(json.dumps({"output": str(output), **trial.metrics()}, indent=2))
    if trial.status != "completed":
        return 1
    if args.viewer:
        from .viewer import run_trial_viewer

        run_trial_viewer(trial, realtime=not args.fast, port=args.port)
    return 0


def benchmark(args: argparse.Namespace) -> int:
    cfg_path, cfg = _config(args.config)
    records = []
    for n in args.num_envs:
        if args.backend == "gpu":
            from .sim.mjlab_backend import MjWarpROV

            sim = MjWarpROV(cfg, num_envs=n)
            sim.step(scenario_command("forward-turn", sim.time, cfg))  # warm kernels before timing
            start = time.perf_counter()
            for _ in range(args.steps):
                sim.step(scenario_command("forward-turn", sim.time, cfg))
            elapsed = time.perf_counter() - start
            records.append(
                {
                    "num_envs": n,
                    "control_steps_each": args.steps,
                    "elapsed_s": elapsed,
                    "transitions_per_second": n * args.steps / elapsed,
                    "backend": "mujoco_warp_cuda",
                }
            )
            continue
        sims = [CpuROV(cfg) for _ in range(n)]
        start = time.perf_counter()
        for _ in range(args.steps):
            for sim in sims:
                sim.step(scenario_command("forward-turn", sim.time, cfg))
        elapsed = time.perf_counter() - start
        records.append(
            {
                "num_envs": n,
                "control_steps_each": args.steps,
                "elapsed_s": elapsed,
                "transitions_per_second": n * args.steps / elapsed,
                "backend": "cpu_sequential_reference",
            }
        )
    print(json.dumps({"config": str(cfg_path), "results": records}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="rov-sim")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser(
        "doctor", help="Check installed packages and optionally execute a GPU kernel"
    )
    p.add_argument("--gpu", action="store_true")
    p.set_defaults(func=doctor)
    p = sub.add_parser("validate", help="Run basic model checks")
    p.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    p.add_argument("--config")
    p.set_defaults(func=validate)
    p = sub.add_parser("preflight", help="Summarize a profile before implementing controllers")
    p.add_argument("--config")
    p.set_defaults(func=preflight)
    p = sub.add_parser(
        "track", help="Run a fixed, literature-motivated maneuver benchmark case"
    )
    p.add_argument("--config")
    p.add_argument("--case", choices=MANEUVER_BENCHMARK_CASES, default="depth-only")
    p.add_argument(
        "--controller",
        choices=TRACK_CONTROLLERS,
        default="cascade",
        help="Controller factory/variant to use (default: cascade)",
    )
    p.add_argument(
        "--controller-checkpoint",
        type=Path,
        help=(
            "Saved RL checkpoint (required with --controller tabular-rl, dqn-rl "
            "or ppo-rl)"
        ),
    )
    p.add_argument("--speed", type=float, metavar="M/S", help="Retime the same spatial trajectory")
    p.add_argument("--duration", type=float)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--position-noise", type=float, default=0.0, metavar="M")
    p.add_argument("--attitude-noise", type=float, default=0.0, metavar="RAD")
    p.add_argument("--encoder-noise", type=float, default=0.0, metavar="M")
    p.add_argument("--position-delay", type=float, default=0.0, metavar="S")
    p.add_argument("--command-delay", type=float, default=0.0, metavar="S")
    p.add_argument("--computation-latency", type=float, default=0.0, metavar="S")
    p.add_argument("--success-tolerance", type=float, metavar="M")
    p.add_argument("--output", help="New result directory; existing directories are not overwritten")
    p.add_argument("--viewer", action="store_true", help="Play the recorded trial in the browser")
    p.add_argument("--fast", action="store_true", help="Play back at 100 frames per second")
    p.add_argument("--port", type=int, default=8080)
    p.set_defaults(func=track)
    p = sub.add_parser("replay", help="Replay a saved trial or demo output directory")
    p.add_argument("recording", help="Path to a saved output directory")
    p.add_argument("--fast", action="store_true", help="Play back at 100 frames per second")
    p.add_argument("--port", type=int, default=8080)
    p.set_defaults(func=replay)
    p = sub.add_parser("demo", help="Run a scripted, force-driven scenario")
    p.add_argument("--scenario", choices=SCENARIOS, default="forward-turn")
    p.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    p.add_argument("--config")
    p.add_argument("--duration", type=float)
    p.add_argument("--viewer", action="store_true")
    p.add_argument(
        "--fast", action="store_true", help="Run the viewer scenario without real-time pacing"
    )
    p.add_argument("--realtime", action="store_true", help="Pace a headless demo to real time")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--output")
    p.set_defaults(func=demo)
    p = sub.add_parser("benchmark", help="Measure CPU or GPU throughput after warmup")
    p.add_argument("--num-envs", type=int, nargs="+", default=[1])
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    p.add_argument("--config")
    p.set_defaults(func=benchmark)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
