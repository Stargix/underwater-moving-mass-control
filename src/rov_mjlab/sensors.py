"""Causal measurement proxies; no image formation or raw IMU simulation.

Position represents external localization, attitude a fused orientation estimate,
and rail position an encoder. Noise/latency defaults are ideal, not hardware specs.
Velocities are derived from delivered measurements, never copied from truth.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class SensorCfg:
    position_hz: float = 25.0
    attitude_hz: float = 50.0
    encoder_hz: float = 50.0
    position_delay_s: float = 0.0
    attitude_delay_s: float = 0.0
    encoder_delay_s: float = 0.0
    position_std_m: float = 0.0
    attitude_std_rad: float = 0.0
    gyro_std_rad_s: float = 0.0
    encoder_std_m: float = 0.0
    position_dropout: float = 0.0
    velocity_filter_s: float = 0.15

    def __post_init__(self):
        values = list(vars(self).values())
        if not np.isfinite(values).all() or min(values) < 0:
            raise ValueError("Sensor parameters must be finite and nonnegative")
        if min(self.position_hz, self.attitude_hz, self.encoder_hz) <= 0:
            raise ValueError("Sensor rates must be positive")
        if self.position_dropout > 1:
            raise ValueError("Dropout must be a probability")


class Measurements:
    def __init__(self, cfg: SensorCfg, control_hz: float, seed: int):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.pending = {name: deque() for name in ("position", "attitude", "encoder")}
        self.latest = {}
        self.periods = {}
        for name in self.pending:
            ratio = control_hz / getattr(cfg, f"{name}_hz")
            if ratio < 1 or not np.isclose(ratio, round(ratio)):
                raise ValueError("Sensor periods must be integer multiples of the control period")
            self.periods[name] = round(ratio)
        self.control_hz = control_hz
        self.tick = 0

    def update(self, truth: dict) -> dict:
        t = float(truth["time_s"])
        if not np.isclose(t, self.tick / self.control_hz, atol=1e-9):
            raise ValueError("Measurements must receive every control tick, starting at time zero")
        for name, period in self.periods.items():
            if self.tick % period == 0:
                sample = self._sample(name, truth)
                if sample is not None:
                    ready = t + getattr(self.cfg, f"{name}_delay_s")
                    self.pending[name].append((ready, t, sample))
            while self.pending[name] and self.pending[name][0][0] <= t + 1e-12:
                _, stamp, sample = self.pending[name].popleft()
                self._deliver(name, stamp, sample)
        self.tick += 1
        result = {"time_s": t}
        for name in self.pending:
            stamp, fields = self.latest.get(name, (None, {}))
            result[f"{name}_sample_time_s"] = stamp
            result[f"{name}_age_s"] = None if stamp is None else t - stamp
            result.update(
                {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in fields.items()}
            )
        return result

    def _sample(self, name, truth):
        cfg, rng = self.cfg, self.rng
        if name == "position":
            if rng.random() < cfg.position_dropout:
                return None
            return {
                "position_world_m": truth["position_world_m"] + rng.normal(0, cfg.position_std_m, 3)
            }
        if name == "attitude":
            q = truth["quaternion_wxyz"]
            rotation = Rotation.from_quat(q[[1, 2, 3, 0]])
            noisy = rotation * Rotation.from_rotvec(rng.normal(0, cfg.attitude_std_rad, 3))
            gyro = rotation.inv().apply(truth["angular_velocity_world_rad_s"])
            return {
                "quaternion_wxyz": noisy.as_quat()[[3, 0, 1, 2]],
                "angular_velocity_body_rad_s": gyro + rng.normal(0, cfg.gyro_std_rad_s, 3),
            }
        return {"rail_position_m": truth["rail_position_m"] + rng.normal(0, cfg.encoder_std_m)}

    def _deliver(self, name, stamp, sample):
        if name in ("position", "encoder"):
            old_stamp, old = self.latest.get(name, (None, {}))
            key = "position_world_m" if name == "position" else "rail_position_m"
            velocity_key = (
                "linear_velocity_world_m_s" if name == "position" else "rail_velocity_m_s"
            )
            if old_stamp is not None:
                dt = stamp - old_stamp
                raw = (sample[key] - old[key]) / dt
                previous = old.get(velocity_key)
                alpha = dt / (self.cfg.velocity_filter_s + dt)
                sample[velocity_key] = (
                    raw if previous is None else previous + alpha * (raw - previous)
                )
            else:
                sample[velocity_key] = None
        self.latest[name] = (stamp, sample)
