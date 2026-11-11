"""Smooth, time-indexed position references with explicit velocity and preview."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Maneuver:
    speed_m_s: float = 0.15
    turn_amplitude_m: float = 0.4
    depth_amplitude_m: float = 0.25
    period_s: float = 20.0
    phase_rad: float = 0.0
    depth_m: float = 3.0
    ramp_s: float = 3.0

    def __post_init__(self):
        if not np.isfinite(list(vars(self).values())).all():
            raise ValueError("Reference parameters must be finite")
        if min(self.period_s, self.depth_m, self.ramp_s) <= 0:
            raise ValueError("Reference period, depth and startup duration must be positive")

    def sample(self, time_s: float) -> tuple[np.ndarray, np.ndarray]:
        """C2 startup blends stationary initial position into a cruising maneuver.

        Acceleration demand and physical trackability still need pilot evaluation;
        smoothness does not guarantee feasibility for an underactuated vehicle.
        """
        t = float(time_s)
        if not np.isfinite(t) or t < 0:
            raise ValueError("Reference time must be finite and nonnegative")
        a = min(t / self.ramp_s, 1.0)
        blend = 10 * a**3 - 15 * a**4 + 6 * a**5
        blend_dot = (30 * a**2 - 60 * a**3 + 30 * a**4) / self.ramp_s if a < 1 else 0.0
        w = 2 * np.pi / self.period_s
        p = np.array(
            [
                self.speed_m_s * t,
                self.turn_amplitude_m * np.sin(w * t),
                self.depth_amplitude_m * (np.sin(w * t + self.phase_rad) - np.sin(self.phase_rad)),
            ]
        )
        v = np.array(
            [
                self.speed_m_s,
                self.turn_amplitude_m * w * np.cos(w * t),
                self.depth_amplitude_m * w * np.cos(w * t + self.phase_rad),
            ]
        )
        return np.array([0.0, 0.0, -self.depth_m]) + blend * p, blend * v + blend_dot * p

    def preview(self, times_s) -> tuple[np.ndarray, np.ndarray]:
        samples = [self.sample(t) for t in times_s]
        return np.stack([s[0] for s in samples]), np.stack([s[1] for s in samples])
