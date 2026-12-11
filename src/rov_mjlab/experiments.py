"""One causal experiment loop for motor-level controllers and repeatable trials."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np

from .logging import _jsonable
from .params import ROVCfg
from .references import ReferenceTrajectory
from .scenarios import Command, motor_commands
from .sensors import Measurements, SensorCfg
from .sim.cpu_backend import CpuROV


@dataclass(frozen=True)
class Pulse:
    start_s: float
    duration_s: float
    force_world_n: tuple[float, float, float]

    def __post_init__(self):
        if (
            not np.isfinite([self.start_s, self.duration_s, *self.force_world_n]).all()
            or self.start_s < 0
            or self.duration_s <= 0
            or len(self.force_world_n) != 3
        ):
            raise ValueError("Pulse needs a nonnegative start, positive duration and finite force")


@dataclass(frozen=True)
class TrialCfg:
    duration_s: float = 10.0
    seed: int = 7
    sensors: SensorCfg = field(default_factory=SensorCfg)
    command_delay_s: float = 0.0
    computation_latency_s: float = 0.0
    tracking_tolerance_m: float | None = None
    current_world_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pulses: tuple[Pulse, ...] = ()
    rail_command_delay_s: float = 0.0
    deadline_s: float | None = None

    def __post_init__(self):
        values = [
            self.duration_s, self.command_delay_s, self.computation_latency_s,
            self.rail_command_delay_s,
        ]
        if self.tracking_tolerance_m is not None:
            values.append(self.tracking_tolerance_m)
        if not np.isfinite(values).all() or min(values) < 0:
            raise ValueError("Trial timing and tracking tolerance must be finite and nonnegative")
        if self.deadline_s is not None and (not np.isfinite(self.deadline_s) or self.deadline_s <= 0):
            raise ValueError("Deadline must be finite and positive")
        if self.tracking_tolerance_m == 0:
            raise ValueError("Tracking tolerance must be positive when supplied")


@dataclass
class Trial:
    vehicle: ROVCfg
    settings: TrialCfg
    reference: ReferenceTrajectory
    controller: str
    states: list[dict]
    observations: list[dict]
    actions: list[dict]
    computation_s: list[float]
    controller_log: list[dict]
    controller_parameters: dict
    status: str
    failure: str | None

    def metrics(self) -> dict:
        times = np.array([s["time_s"] for s in self.states])
        positions = np.stack([s["position_world_m"] for s in self.states])
        target, _ = self.reference.preview(times)
        error = positions - target
        errors = np.linalg.norm(error, axis=1)
        computation = np.asarray(self.computation_s)
        active_log = [row for row in self.controller_log if not row.get("safe_hold", False)]
        metrics = {
            "status": self.status,
            "failure": self.failure,
            "completed_duration_s": float(times[-1]),
            "position_rmse_m": float(np.sqrt(np.mean(errors**2))),
            "position_max_error_m": float(errors.max()),
            "position_rmse_x_m": float(np.sqrt(np.mean(error[:, 0] ** 2))),
            "position_rmse_y_m": float(np.sqrt(np.mean(error[:, 1] ** 2))),
            "position_rmse_z_m": float(np.sqrt(np.mean(error[:, 2] ** 2))),
            "position_max_abs_x_m": float(np.max(np.abs(error[:, 0]))),
            "position_max_abs_y_m": float(np.max(np.abs(error[:, 1]))),
            "position_max_abs_z_m": float(np.max(np.abs(error[:, 2]))),
            "controller_p95_s": float(np.quantile(computation, 0.95)) if len(computation) else None,
            "deadline_misses": int(np.sum(computation > 1 / self.vehicle.control_hz)),
            "tracking_success": None,
            "tracking_success_note": "Configure a tracking tolerance to classify the maneuver.",
            "tracking_claim": (
                "metrics for this trial only; no success or recovery threshold inferred"
            ),
        }
        overlap = getattr(self.reference, "reference_demand_overlap_s", None)
        if overlap is not None:
            metrics["reference_demand_overlap_s"] = float(overlap)
        phases = getattr(self.reference, "phases", ())
        phase_metrics = {}
        for name, start_s, end_s in phases:
            mask = (times >= start_s) & (times <= end_s)
            if np.any(mask):
                phase_error = error[mask]
                phase_metrics[name] = {
                    "samples": int(mask.sum()),
                    "rmse_x_m": float(np.sqrt(np.mean(phase_error[:, 0] ** 2))),
                    "rmse_y_m": float(np.sqrt(np.mean(phase_error[:, 1] ** 2))),
                    "rmse_z_m": float(np.sqrt(np.mean(phase_error[:, 2] ** 2))),
                    "max_abs_z_m": float(np.max(np.abs(phase_error[:, 2]))),
                }
        if phase_metrics:
            metrics["phase_metrics"] = phase_metrics
        maneuver_mask = np.zeros(len(times), dtype=bool)
        depth_mask = np.zeros(len(times), dtype=bool)
        turn_mask = np.zeros(len(times), dtype=bool)
        maneuver_ends = []
        for name, start_s, end_s in phases:
            if name in {"turn", "descent", "depth_descent", "depth_ascent"}:
                phase_mask = (times >= start_s) & (times <= end_s)
                maneuver_mask |= phase_mask
                if name == "turn":
                    turn_mask |= phase_mask
                else:
                    depth_mask |= phase_mask
                maneuver_ends.append(end_s)
        if np.any(depth_mask):
            metrics["depth_tracking_rmse_m"] = float(np.sqrt(np.mean(error[depth_mask, 2] ** 2)))
        if np.any(turn_mask):
            metrics["turn_horizontal_rmse_m"] = float(
                np.sqrt(np.mean(np.sum(error[turn_mask, :2] ** 2, axis=1)))
            )
        if self.settings.tracking_tolerance_m is not None and maneuver_ends:
            metrics["tracking_success"] = False
            metrics["tracking_success_note"] = (
                "Pass requires every maneuver phase to finish within the configured "
                "position-error tolerance; computation timing is reported separately."
            )
            metrics["tracking_claim"] = "classification uses a user-specified tolerance"
        if np.any(maneuver_mask):
            maneuver_error = error[maneuver_mask]
            maneuver_max_error = float(np.max(np.linalg.norm(maneuver_error, axis=1)))
            metrics["maneuver_position_rmse_m"] = float(
                np.sqrt(np.mean(np.sum(maneuver_error**2, axis=1)))
            )
            metrics["maneuver_position_max_error_m"] = maneuver_max_error
            metrics["maneuver_samples"] = int(maneuver_mask.sum())
            if self.settings.tracking_tolerance_m is not None:
                recovery_mask = np.zeros(len(times), dtype=bool)
                for name, start_s, end_s in phases:
                    if name in {"recovery", "depth_hold"}:
                        recovery_mask |= (times >= start_s) & (times <= end_s)
                metrics["tracking_success"] = bool(
                    self.status == "completed"
                    and times[-1] + 1e-9 >= max(maneuver_ends)
                    and times[-1] + 1e-9 >= getattr(self.reference, "duration_s", times[-1])
                    and maneuver_max_error <= self.settings.tracking_tolerance_m
                    and (
                        not np.any(recovery_mask)
                        or float(np.max(errors[recovery_mask]))
                        <= self.settings.tracking_tolerance_m
                    )
                )
        if active_log:
            for key in ("surge_saturated", "yaw_saturated", "rail_saturated"):
                metrics[key + "_fraction"] = float(
                    np.mean([bool(row.get(key, False)) for row in active_log])
                )
            metrics["peak_abs_motor_command"] = float(
                max(
                    max(
                        abs(row.get("left_motor_command", 0.0)),
                        abs(row.get("right_motor_command", 0.0)),
                    )
                    for row in active_log
                )
            )
        return metrics


def _ticks(seconds, hz, *, positive=False):
    count = seconds * hz
    if (
        not np.isfinite(count)
        or count < 0
        or (positive and count == 0)
        or not np.isclose(count, round(count))
    ):
        raise ValueError("Trial times must align to the control grid")
    return round(count)


def grid_aligned_duration(duration_s: float, control_hz: float) -> float:
    """End at the first control tick at or after the reference ends."""
    ticks = duration_s * control_hz
    nearest = round(ticks)
    count = nearest if abs(ticks - nearest) <= 1e-9 and nearest > 0 else ceil(ticks)
    return count / control_hz


def run_trial(
    vehicle: ROVCfg,
    settings: TrialCfg,
    reference: ReferenceTrajectory,
    controller: Callable[[dict, ReferenceTrajectory], Command],
    *,
    controller_name: str,
) -> Trial:
    """Fresh vehicle/controller episode. Pass a fresh controller instance per trial.

    Controllers receive measurements and the reference, not truth, actual motor
    forces, water current or the pulse schedule. Timing overruns are recorded;
    By default wall time does not change the simulated delay. If deadline_s is set,
    a late command is discarded and the last accepted command is enqueued. This
    is a discrete-time deadline model, not a real-time scheduler.
    """
    count = _ticks(settings.duration_s, vehicle.control_hz, positive=True)
    delay = _ticks(
        settings.command_delay_s + settings.computation_latency_s,
        vehicle.control_hz,
    )
    rail_delay = _ticks(settings.rail_command_delay_s, vehicle.control_hz)
    pulse_windows = [
        (
            _ticks(p.start_s, vehicle.control_hz),
            _ticks(p.duration_s, vehicle.control_hz, positive=True),
            p,
        )
        for p in settings.pulses
    ]
    current = np.asarray(settings.current_world_m_s, dtype=float)
    if current.shape != (3,) or not np.isfinite(current).all():
        raise ValueError("Trial current must be a finite three-vector")
    sim = CpuROV(vehicle)
    sensors = Measurements(settings.sensors, vehicle.control_hz, settings.seed)
    last_accepted = Command()
    pending = deque([Command()] * delay)
    pending_rail = deque([sim.rail_reference] * rail_delay)
    result = Trial(
        vehicle=vehicle,
        settings=settings,
        reference=reference,
        controller=controller_name,
        states=[sim.state()],
        observations=[],
        actions=[],
        computation_s=[],
        controller_log=[],
        controller_parameters=dict(getattr(controller, "parameters", {})),
        status="completed",
        failure=None,
    )
    for tick in range(count):
        observation = sensors.update(result.states[-1])
        start = perf_counter()
        requested = controller(observation, reference)
        elapsed = perf_counter() - start
        if not isinstance(requested, Command):
            raise TypeError("Controller must return Command")
        motor_commands(requested, vehicle)
        if (
            requested.current_world_m_s is not None
            or np.any(requested.push_world_n)
            or np.any(requested.wrench_body)
        ):
            raise ValueError("Controllers may command motors and carriage only")
        deadline_missed = settings.deadline_s is not None and elapsed > settings.deadline_s
        submitted = last_accepted if deadline_missed else requested
        if not deadline_missed:
            last_accepted = requested
        pending.append(submitted)
        applied = pending.popleft()
        if rail_delay:
            pending_rail.append(applied.rail_position)
            applied = replace(applied, rail_position=pending_rail.popleft())
        applied_rail_target = (
            float(np.clip(applied.rail_position, *vehicle.rail_range))
            if vehicle.moving_mass
            else 0.0
        )
        force = np.zeros(3)
        for first, length, pulse in pulse_windows:
            if first <= tick < first + length:
                force += pulse.force_world_n
        result.observations.append(observation)
        result.computation_s.append(elapsed)
        diagnostics = getattr(controller, "last_diagnostics", None)
        if diagnostics:
            result.controller_log.append(dict(diagnostics))
        action = {
            "time_s": sim.time,
            "deadline_missed": deadline_missed,
            "submitted_motors": motor_commands(submitted, vehicle),
            "submitted_rail_m": submitted.rail_position,
            "requested_motors": motor_commands(requested, vehicle),
            "applied_motors": motor_commands(applied, vehicle),
            "requested_rail_m": requested.rail_position,
            "delayed_rail_command_m": applied.rail_position,
            "clipped_rail_target_m": applied_rail_target,
            "rail_command_was_clipped": not np.isclose(applied_rail_target, applied.rail_position),
            "push_world_n": force,
        }
        result.actions.append(action)
        try:
            sim.step(replace(applied, current_world_m_s=tuple(current), push_world_n=tuple(force)))
        except FloatingPointError as exc:
            result.status, result.failure = "numerical_failure", str(exc)
            break
        except ValueError as exc:
            if "submerged operating domain" not in str(exc):
                raise
            result.status, result.failure = "domain_exit", str(exc)
            break
        action["rail_reference_after_step_m"] = sim.rail_reference
        action["rail_position_after_step_m"] = sim.rail_position
        result.states.append(sim.state())
    return result


def save_trial(trial: Trial, output: Path) -> None:
    """Write a new result directory; never overwrite an existing experiment."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    source_hash = hashlib.sha256()
    for path in sorted((root / "src").rglob("*.py")):
        source_hash.update(str(path.relative_to(root)).encode())
        source_hash.update(path.read_bytes())
    metadata = {
        "vehicle": asdict(trial.vehicle),
        "trial": asdict(trial.settings),
        "reference": asdict(trial.reference),
        "controller": trial.controller,
        "controller_parameters": trial.controller_parameters,
        "metrics": trial.metrics(),
        "source_sha256": source_hash.hexdigest(),
        "packages": {
            name: importlib.metadata.version(name) for name in ("mujoco", "numpy", "scipy")
        },
    }
    (output / "metadata.json").write_text(
        json.dumps(_jsonable(metadata), indent=2), encoding="utf-8"
    )
    for name, rows in (
        ("truth", trial.states),
        ("observations", trial.observations),
        ("actions", trial.actions),
        ("controller", trial.controller_log),
    ):
        with (output / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(_jsonable(row), allow_nan=False) + "\n")
    np.savez_compressed(output / "controller_timing.npz", computation_s=trial.computation_s)
