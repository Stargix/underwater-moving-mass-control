"""Independent Fossen body-state oracle; does not call the MuJoCo force adapter."""

from __future__ import annotations

from dataclasses import replace

import mujoco
import numpy as np
from scipy.integrate import solve_ivp

from ._vendor.fossen_gnc import Rzyx, Tzyx, gvect, m2c
from .frames import quaternion_angle_error
from .scenarios import Command
from .sim.cpu_backend import CpuROV

H = np.array([1.0, -1.0, -1.0])
H6 = np.tile(H, 2)


def reference_rhs(cfg, state, wrench_flu, current_flu):
    """Equations in FRD/NED, using the unmodified upstream m2c/gvect routines."""
    eta, nu = state[:6], state[6:]
    rot = Rzyx(*eta[3:])
    mr = np.diag([cfg.mass] * 3 + list(cfg.total_inertia))
    ma = np.diag(cfg.added_mass)
    current_body = rot.T @ (H * np.asarray(current_flu))
    nr = nu.copy()
    nr[:3] -= current_body
    damping = np.array((*cfg.drag_linear_v, *cfg.drag_linear_w)) * nr
    damping += np.array((*cfg.drag_quadratic_v, *cfg.drag_quadratic_w)) * np.abs(nr) * nr
    restoring = gvect(
        cfg.mass * cfg.gravity,
        cfg.water_density * cfg.volume * cfg.gravity,
        eta[4],
        eta[3],
        np.zeros(3),
        H * np.asarray(cfg.buoyancy_center),
    )
    current_dot = np.r_[-np.cross(nu[3:], current_body), np.zeros(3)]
    nudot = np.linalg.solve(
        mr + ma,
        H6 * np.asarray(wrench_flu)
        - m2c(mr, nu) @ nu
        - m2c(ma, nr) @ nr
        - damping
        - restoring
        + ma @ current_dot,
    )
    return np.r_[rot @ nu[:3], Tzyx(eta[3], eta[4]) @ nu[3:], nudot]


def reference_initial(cfg):
    return np.r_[H * np.asarray(cfg.initial_position), 0.0, 0.0, -cfg.initial_yaw, np.zeros(6)]


def reference_rollout(
    cfg, duration=5.0, wrench=(12.0, 3.0, 0.0, 0.0, 0.2, -0.4), current=(0.08, -0.03, 0.0)
):
    if cfg.moving_mass:
        raise ValueError("Independent rigid-body reference requires bluerov2_reference.yaml")
    final = solve_ivp(
        lambda t, y: reference_rhs(cfg, y, wrench, current),
        [0, duration],
        reference_initial(cfg),
        method="DOP853",
        rtol=1e-11,
        atol=1e-12,
    ).y[:, -1]
    rotation_flu = np.diag(H) @ Rzyx(*final[3:6]) @ np.diag(H)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rotation_flu.reshape(-1))
    return H * final[:3], quat, H6 * final[6:]


def reference_report(cfg, duration=5.0):
    wrench, current = (12.0, 3.0, 0.0, 0.0, 0.2, -0.4), (0.08, -0.03, 0.0)
    position, quat, velocity = reference_rollout(cfg, duration, wrench, current)
    records = []
    for dt in (cfg.timestep, cfg.timestep / 2):
        testcfg = replace(cfg, timestep=dt)
        sim = CpuROV(testcfg)
        for _ in range(round(duration * cfg.control_hz)):
            sim.step(Command(wrench_body=wrench, current_world_m_s=current))
        nu = sim.jacobian_body() @ sim.data.qvel
        records.append(
            {
                "timestep_s": dt,
                "position_error_m": float(np.linalg.norm(sim.position - position)),
                "attitude_error_deg": float(
                    np.rad2deg(quaternion_angle_error(sim.quaternion, quat))
                ),
                "linear_velocity_error_m_s": float(np.linalg.norm(nu[:3] - velocity[:3])),
                "angular_velocity_error_rad_s": float(np.linalg.norm(nu[3:] - velocity[3:])),
            }
        )
    success = all(
        r["position_error_m"] < 0.01
        and r["attitude_error_deg"] < 0.5
        and r["linear_velocity_error_m_s"] < 0.01
        and r["angular_velocity_error_rad_s"] < 0.01
        for r in records
    )
    success &= records[1]["position_error_m"] <= records[0]["position_error_m"] * 0.7
    return {
        "reference": "PVS m2c/gvect, independent FRD body equations, DOP853",
        "duration_s": duration,
        "cases": records,
        "passed": bool(success),
        "scope": "numerical reproduction of published no-tether model, not new experimental validation",
    }
