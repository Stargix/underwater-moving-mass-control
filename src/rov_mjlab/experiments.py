"""One causal experiment loop for motor-level controllers and repeatable trials."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from .logging import _jsonable
from .params import ROVCfg
from .references import Maneuver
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
    current_world_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pulses: tuple[Pulse, ...] = ()


@dataclass
class Trial:
    vehicle: ROVCfg
    settings: TrialCfg
    reference: Maneuver
    controller: str
    states: list[dict]
    observations: list[dict]
    actions: list[dict]
    computation_s: list[float]
    status: str
    failure: str | None

    def metrics(self) -> dict:
        times = np.array([s["time_s"] for s in self.states])
        positions = np.stack([s["position_world_m"] for s in self.states])
        target, _ = self.reference.preview(times)
        errors = np.linalg.norm(positions - target, axis=1)
        computation = np.asarray(self.computation_s)
        return {
            "status": self.status,
            "failure": self.failure,
            "completed_duration_s": float(times[-1]),
            "position_rmse_m": float(np.sqrt(np.mean(errors**2))),
            "position_max_error_m": float(errors.max()),
            "controller_p95_s": float(np.quantile(computation, 0.95)) if len(computation) else None,
            "deadline_misses": int(np.sum(computation > 1 / self.vehicle.control_hz)),
            "tracking_claim": "metrics for this trial only; no success or recovery threshold inferred",
        }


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


def run_trial(
    vehicle: ROVCfg,
    settings: TrialCfg,
    reference: Maneuver,
    controller: Callable[[dict, Maneuver], Command],
    *,
    controller_name: str,
) -> Trial:
    """Fresh vehicle/controller episode. Pass a fresh controller instance per trial.

    Controllers receive measurements and the reference, not truth, actual motor
    forces, water current or the pulse schedule. Timing overruns are recorded;
    wall-clock execution time does not change the simulated command delay.
    """
    count = _ticks(settings.duration_s, vehicle.control_hz, positive=True)
    delay = _ticks(settings.command_delay_s, vehicle.control_hz)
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
    pending = deque([Command()] * delay)
    result = Trial(
        vehicle, settings, reference, controller_name, [sim.state()], [], [], [], "completed", None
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
        pending.append(requested)
        applied = pending.popleft()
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
        action = {
            "time_s": sim.time,
            "requested_motors": motor_commands(requested, vehicle),
            "applied_motors": motor_commands(applied, vehicle),
            "requested_rail_m": requested.rail_position,
            "delayed_rail_command_m": applied.rail_position,
            "clipped_rail_target_m": applied_rail_target,
            "rail_command_was_clipped": not np.isclose(
                applied_rail_target, applied.rail_position
            ),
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
    ):
        with (output / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(_jsonable(row), allow_nan=False) + "\n")
    np.savez_compressed(output / "controller_timing.npz", computation_s=trial.computation_s)
