"""von Benzon et al. (2022), equations (18) and (19), T200 model.

The published T200 uses normalized voltage, not raw PWM. Other profiles may
declare their own command convention and must not silently reuse the T200 map.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm


def target_force(command, cfg=None):
    u = np.clip(np.asarray(command, dtype=float), -1, 1)
    if cfg is not None and cfg.actuation_model == "piecewise_static":
        return np.interp(u, cfg.thrust_command_knots, cfg.thrust_force_knots)
    return -140.3 * u**9 + 389.9 * u**7 - 404.1 * u**5 + 176 * u**3 + 8.9 * u


def discrete_thruster(dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Companion realization of (6136*s+108700)/(s^3+89*s^2+9258*s+108700).
    ab = np.zeros((4, 4))
    ab[:3, :3] = [[-89, -9258, -108700], [1, 0, 0], [0, 1, 0]]
    ab[0, 3] = 1
    zoh = expm(dt * ab)
    return zoh[:3, :3], zoh[:3, 3], np.array([0, 6136, 108700])


def allocation_matrix(cfg) -> np.ndarray:
    return np.column_stack(
        [np.r_[t.direction, np.cross(t.position, t.direction)] for t in cfg.thrusters]
    )


def invert_force(force: np.ndarray, cfg=None) -> np.ndarray:
    if cfg is not None and cfg.actuation_model == "piecewise_static":
        force = np.clip(force, cfg.thrust_force_knots[0], cfg.thrust_force_knots[-1])
        return np.interp(force, cfg.thrust_force_knots, cfg.thrust_command_knots)
    low, high = np.full_like(force, -1.0), np.full_like(force, 1.0)
    for _ in range(50):
        mid = (low + high) / 2
        mask = target_force(mid, cfg) < force
        low = np.where(mask, mid, low)
        high = np.where(mask, high, mid)
    return (low + high) / 2
