"""Continuous actuator-driven demonstration, NOT an RL policy or validation experiment.

The same two motor commands and physical slider used in the experiments move the
vehicle. A small conventional feedback controller keeps depth away from the
surface/floor; no pose writes, artificial lift, state reset, or changing currents.
"""

from __future__ import annotations

import numpy as np

from .frames import quat_rotate
from .marine.thrusters import invert_force
from .scenarios import Command

# duration, name, surge m/s, yaw rate rad/s, depth m, optional rail demonstration
PHASES = (
    (8, "Weight forward / nose down", 0.0, 0.0, 3.2, 0.18),
    (8, "Weight backward / nose up", 0.0, 0.0, 3.2, -0.18),
    (12, "Forward + dive", 0.27, 0.0, 4.2, None),
    (12, "Right-hand descending arc", 0.26, -0.24, 4.1, None),
    (12, "Forward + climb", 0.27, 0.0, 2.6, None),
    (12, "Turn on the spot: opposite motors", 0.0, 0.35, 3.0, None),
    (12, "Reverse", -0.23, 0.0, 3.0, None),
    (12, "Reverse arc", -0.23, -0.24, 3.7, None),
    (12, "Forward right-hand arc", 0.26, -0.28, 4.0, None),
    (12, "Forward left-hand climbing arc", 0.26, 0.28, 3.0, None),
    (8, "Level cruise / prepare next cycle", 0.23, 0.0, 3.2, None),
)
PERIOD = sum(p[0] for p in PHASES)


def phase_at(t):
    elapsed = t % PERIOD
    for i, phase in enumerate(PHASES):
        if elapsed < phase[0]:
            return i, elapsed, phase
        elapsed -= phase[0]
    return 0, 0.0, PHASES[0]


def showcase_command(t, cfg, state):
    if len(cfg.thrusters) != 2 or cfg.moving_mass <= 0:
        raise ValueError("showcase requires the two-thruster moving-mass configuration")
    index, elapsed, phase = phase_at(t)
    previous = PHASES[(index - 1) % len(PHASES)]
    # Two-second smoothstep transitions, no abrupt depth/velocity targets.
    blend = float(np.clip(elapsed / 2.0, 0, 1))
    blend = blend * blend * (3 - 2 * blend)
    surge, yaw_rate, depth = (1 - blend) * np.asarray(previous[2:5]) + blend * np.asarray(
        phase[2:5]
    )
    position = np.asarray(state["position_world_m"])
    velocity = np.asarray(state["linear_velocity_world_m_s"])
    q = np.asarray(state["quaternion_wxyz"])
    inverse_q = q * [1, -1, -1, -1]
    body_velocity = quat_rotate(inverse_q, velocity)
    body_omega = quat_rotate(inverse_q, np.asarray(state["angular_velocity_world_rad_s"]))
    pitch = state["roll_pitch_yaw_rad"][1]
    # The demonstration is for the fixed, horizontal, symmetric motor layout.
    y_left, y_right = (thruster.position[1] for thruster in cfg.thrusters)
    if not (y_left > 0 > y_right and np.isclose(y_left, -y_right)) or any(
        not np.allclose(thruster.direction, [1, 0, 0]) for thruster in cfg.thrusters
    ):
        raise ValueError("showcase needs symmetric left/right horizontal thrusters")

    vz_goal = float(np.clip(0.30 * (-depth - position[2]) - 0.5 * velocity[2], -0.10, 0.10))
    # While stopped/spinning, no heave actuator exists: slow sinking is physical.
    pitch_goal = (
        float(np.arcsin(np.clip(-vz_goal / surge, -0.62, 0.62))) if abs(surge) > 0.10 else 0.0
    )
    restoring = cfg.water_density * cfg.volume * cfg.buoyancy_center[2] / cfg.moving_mass
    rail = restoring * np.tan(pitch_goal) + 0.10 * (pitch_goal - pitch) - 0.05 * body_omega[1]
    if phase[5] is not None:
        rail = (1 - blend) * rail + blend * phase[5]

    # Guard the fully-submerged domain using only available propulsion and rail.
    if position[2] > -1.0 or position[2] < -cfg.pool_depth + 1.0:
        surge = 0.26
        pitch_goal = 0.45 if position[2] > -1.0 else -0.45
        rail = restoring * np.tan(pitch_goal) + 0.10 * (pitch_goal - pitch) - 0.05 * body_omega[1]
    rail = float(np.clip(rail, *cfg.rail_range))
    force = cfg.drag_linear_v[0] * surge + cfg.drag_quadratic_v[0] * surge * abs(surge)
    force += 12.0 * (surge - body_velocity[0])
    torque = cfg.drag_linear_w[2] * yaw_rate + cfg.drag_quadratic_w[2] * yaw_rate * abs(yaw_rate)
    torque += 0.7 * (yaw_rate - body_omega[2])
    differential = torque / (y_left - y_right)
    forces = np.clip([force / 2 - differential, force / 2 + differential], -25, 25)
    left, right = invert_force(forces, cfg)
    return Command(float(left), float(right), rail)
