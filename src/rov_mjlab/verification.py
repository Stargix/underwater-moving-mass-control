"""Independent seven-DOF Lagrangian checks for the translating internal mass.

Body velocities are [v, omega, s_dot], in FLU. The mechanical kinetic energy is
that of a hull and a finite rigid block at r=[s,0,0]. Kirchhoff's body equations
and the rail Euler-Lagrange equation retain dM/ds; no slow-mass approximation.
See Fossen's marine-craft model and Rambech et al., arXiv:2510.25479, sec. 2.
This is a numerical oracle, not an experimentally identified vehicle model.
"""

from __future__ import annotations

import numpy as np

from ._vendor.fossen_gnc import m2c
from .params import ROVCfg


def _skew(v):
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def carriage_matrices(cfg: ROVCfg, position: float) -> tuple[np.ndarray, np.ndarray]:
    """Dry kinetic matrix and its analytic derivative with respect to rail travel."""
    m = cfg.moving_mass
    if m <= 0:
        raise ValueError("Carriage oracle requires a moving mass")
    e = np.array([1.0, 0.0, 0.0])
    r = position * e
    sr, se = _skew(r), _skew(e)
    mass = np.zeros((7, 7))
    mass[:3, :3] = cfg.mass * np.eye(3)
    mass[:3, 3:6] = -m * sr
    mass[3:6, :3] = m * sr
    mass[3:6, 3:6] = np.diag(cfg.total_inertia) - m * sr @ sr
    mass[:3, 6] = mass[6, :3] = m * e
    mass[6, 6] = m
    derivative = np.zeros((7, 7))
    derivative[:3, 3:6] = -m * se
    derivative[3:6, :3] = m * se
    derivative[3:6, 3:6] = -m * (se @ sr + sr @ se)
    return mass, derivative


def carriage_acceleration(
    cfg: ROVCfg,
    rotation: np.ndarray,
    nu: np.ndarray,
    position: float,
    speed: float,
    effort: float,
    wrench_body,
    current_world,
) -> np.ndarray:
    """Body velocity derivatives and rail acceleration, away from joint stops.

    Does not import MuJoCo or call its force adapter. The caller supplies actual
    joint effort and motor wrench, avoiding dependence on the servo implementation.
    """
    mass, derivative = carriage_matrices(cfg, position)
    velocity = np.r_[nu, speed]
    momentum = mass @ velocity
    bias = derivative @ velocity * speed
    bias[:3] += np.cross(nu[3:], momentum[:3])
    bias[3:6] += np.cross(nu[3:], momentum[3:6]) + np.cross(nu[:3], momentum[:3])
    bias[6] -= 0.5 * velocity @ derivative @ velocity

    added = np.diag(cfg.added_mass)
    mass[:6, :6] += added
    current_body = rotation.T @ np.asarray(current_world)
    relative = nu - np.r_[current_body, np.zeros(3)]
    damping = np.array((*cfg.drag_linear_v, *cfg.drag_linear_w)) * relative
    damping += np.array((*cfg.drag_quadratic_v, *cfg.drag_quadratic_w)) * abs(relative) * relative
    hydro = -m2c(added, relative) @ relative - damping
    hydro[:3] += added[:3, :3] @ -np.cross(nu[3:], current_body)
    gravity = rotation.T @ np.array([0.0, 0.0, -cfg.gravity])
    buoyancy = rotation.T @ np.array([0.0, 0.0, cfg.water_density * cfg.volume * cfg.gravity])
    force = np.r_[np.asarray(wrench_body) + hydro, effort]
    force[:3] += cfg.mass * gravity + buoyancy
    force[3:6] += np.cross([position, 0.0, 0.0], cfg.moving_mass * gravity)
    force[3:6] += np.cross(cfg.buoyancy_center, buoyancy)
    force[6] += cfg.moving_mass * gravity[0]
    return np.linalg.solve(mass, force - bias)


def wet_kinetic_energy(cfg: ROVCfg, nu, position: float, speed: float) -> float:
    mass, _ = carriage_matrices(cfg, position)
    mass[:6, :6] += np.diag(cfg.added_mass)
    velocity = np.r_[nu, speed]
    return float(0.5 * velocity @ mass @ velocity)
