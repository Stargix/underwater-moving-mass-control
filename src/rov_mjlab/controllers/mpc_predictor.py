"""Reduced, batched Charlie dynamics for control prediction."""

import numpy as np

from ..marine.thrusters import allocation_matrix, target_force
from ..params import ROVCfg


def _cross(left, right):
    """Cross product for broadcast arrays whose final axis holds XYZ."""
    lx, ly, lz = np.moveaxis(left, -1, 0)
    rx, ry, rz = np.moveaxis(right, -1, 0)
    return np.stack((ly * rz - lz * ry, lz * rx - lx * rz, lx * ry - ly * rx), axis=-1)


class ReducedPredictor:
    """World position/velocity, yaw, pitch, body rates, and rail position/reference."""

    state_size = 12

    def __init__(self, vehicle: ROVCfg, rail_lag_s: float = 0.25):
        if not np.isfinite(rail_lag_s) or rail_lag_s < 0:
            raise ValueError("Rail lag must be finite and nonnegative")
        self.vehicle = vehicle
        self.rail_lag_s = rail_lag_s
        self.allocation = allocation_matrix(vehicle)
        self.added = np.asarray(vehicle.added_mass)
        self.mass = vehicle.mass + self.added[:3]
        self.inertia = np.asarray(vehicle.total_inertia) + self.added[3:]
        self.linear_v = np.asarray(vehicle.drag_linear_v)
        self.quadratic_v = np.asarray(vehicle.drag_quadratic_v)
        self.linear_w = np.asarray(vehicle.drag_linear_w)
        self.quadratic_w = np.asarray(vehicle.drag_quadratic_w)
        self.buoyancy = vehicle.water_density * vehicle.volume * vehicle.gravity
        self.net_buoyancy = self.buoyancy - vehicle.mass * vehicle.gravity

    def step(self, state, action, dt):
        """Integrate a short prediction interval with normalized actuator inputs."""
        state = np.asarray(state, dtype=float).copy()
        action = np.asarray(action)
        motor_force = target_force(action[..., :2], self.vehicle)
        wrench = motor_force @ self.allocation.T
        rail_rate = self.vehicle.rail_reference_slew_rate * action[..., 2]
        substeps = max(1, int(np.ceil(dt / 0.1)))
        step = dt / substeps
        for _ in range(substeps):
            self._substep(state, wrench, rail_rate, step)
        return state

    def _substep(self, state, wrench, rail_rate, dt):
        cfg = self.vehicle
        yaw, pitch = state[..., 6], state[..., 7]
        cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
        zeros = np.zeros_like(yaw)
        forward = np.stack((cy * cp, sy * cp, -sp), axis=-1)
        lateral = np.stack((-sy, cy, zeros), axis=-1)
        up = np.stack((cy * sp, sy * sp, cp), axis=-1)
        velocity = state[..., 3:6]
        axes = np.stack((forward, lateral, up), axis=-1)
        body_velocity = (velocity[..., None, :] @ axes)[..., 0, :]
        omega = np.stack((zeros, state[..., 8], state[..., 9]), axis=-1)
        momentum = self.added[:3] * body_velocity
        force = (
            wrench[..., :3]
            - (self.linear_v + self.quadratic_v * abs(body_velocity)) * body_velocity
        )
        force = force + self.net_buoyancy * axes[..., 2, :]
        force += self.added[:3] * _cross(omega, body_velocity) - _cross(omega, momentum)
        torque = wrench[..., 3:] - (self.linear_w + self.quadratic_w * abs(omega)) * omega
        torque -= _cross(body_velocity, momentum) + _cross(omega, self.added[3:] * omega)
        rail = state[..., 10]
        torque[..., 1] += cfg.moving_mass * cfg.gravity * rail * cp
        torque[..., 1] -= self.buoyancy * (
            cfg.buoyancy_center[2] * sp + cfg.buoyancy_center[0] * cp
        )
        state[..., 3:6] += dt * (axes @ (force / self.mass)[..., None])[..., 0]
        state[..., :3] += dt * state[..., 3:6]
        state[..., 8:10] += dt * torque[..., 1:3] / self.inertia[1:3]
        state[..., 6] += dt * state[..., 9] / np.maximum(cp, 0.4)
        state[..., 7] += dt * state[..., 8]
        reference = state[..., 11]
        reference[...] = np.clip(reference + dt * rail_rate, *cfg.rail_range)
        alpha = -np.expm1(-dt / self.rail_lag_s) if self.rail_lag_s else 1.0
        rail += alpha * (reference - rail)
