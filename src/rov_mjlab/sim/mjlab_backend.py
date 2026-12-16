"""Warp port of the same published hydrodynamics, including effective wet inertia."""

from __future__ import annotations

import mujoco_warp as mjw
import numpy as np
import warp as wp

from ..marine.thrusters import allocation_matrix, discrete_thruster
from ..params import ROVCfg
from ..scenarios import Command, motor_commands
from .cpu_backend import CpuROV


@wp.kernel
def _motors(
    actions: wp.array2d(dtype=float),
    state: wp.array2d(dtype=wp.vec3),
    thrust: wp.array2d(dtype=float),
    ad: wp.mat33,
    bd: wp.vec3,
    cd: wp.vec3,
    model: int,
    command_knots: wp.array(dtype=float),
    force_knots: wp.array(dtype=float),
    knot_count: int,
):
    env, motor = wp.tid()
    u = wp.clamp(actions[env, motor], -1.0, 1.0)
    if model == 1:
        force = force_knots[0]
        for i in range(1, knot_count):
            if u >= command_knots[i]:
                force = force_knots[i]
            elif u >= command_knots[i - 1]:
                fraction = (u - command_knots[i - 1]) / (command_knots[i] - command_knots[i - 1])
                force = force_knots[i - 1] + fraction * (force_knots[i] - force_knots[i - 1])
        state[env, motor] = wp.vec3(force, 0.0, 0.0)
        thrust[env, motor] = force
    else:
        force = (
            -140.3 * wp.pow(u, 9.0)
            + 389.9 * wp.pow(u, 7.0)
            - 404.1 * wp.pow(u, 5.0)
            + 176.0 * wp.pow(u, 3.0)
            + 8.9 * u
        )
        x = ad * state[env, motor] + bd * force
        state[env, motor] = x
        thrust[env, motor] = wp.dot(cd, x)


@wp.kernel
def _rail(
    actions: wp.array2d(dtype=float),
    reference: wp.array(dtype=float),
    ctrl: wp.array2d(dtype=float),
    qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float),
    xmat: wp.array2d(dtype=wp.mat33),
    motor_count: int,
    actuator: int,
    qpos_id: int,
    dof_id: int,
    body: int,
    low: float,
    high: float,
    rate_step: float,
    kp: float,
    kv: float,
    weight: float,
    max_force: float,
):
    env = wp.tid()
    target = wp.clamp(actions[env, motor_count], low, high)
    value = reference[env] + wp.clamp(target - reference[env], -rate_step, rate_step)
    reference[env] = value
    gravity_joint = weight * xmat[env, body][2, 0]
    effort = kp * (value - qpos[env, qpos_id]) - kv * qvel[env, dof_id] + gravity_joint
    ctrl[env, actuator] = wp.clamp(effort, -max_force, max_force)


@wp.kernel
def _wet_mass(
    M: wp.array2d(dtype=float),
    rowadr: wp.array(dtype=int),
    rownnz: wp.array(dtype=int),
    colind: wp.array(dtype=int),
    xmat: wp.array2d(dtype=wp.mat33),
    body: int,
    added: wp.array(dtype=float),
):
    env, row = wp.tid()
    rot = xmat[env, body]
    for adr in range(rowadr[row], rowadr[row] + rownnz[row]):
        col = colind[adr]
        value = 0.0
        if row < 3 and col < 3:
            for k in range(3):
                value += rot[row, k] * added[k] * rot[col, k]
        elif row >= 3 and row < 6 and col == row:
            value = added[row]
        M[env, adr] += value


@wp.kernel
def _forces(
    qvel: wp.array2d(dtype=float),
    xmat: wp.array2d(dtype=wp.mat33),
    thrust: wp.array2d(dtype=float),
    allocation: wp.array2d(dtype=float),
    current: wp.array2d(dtype=float),
    push: wp.array2d(dtype=float),
    command_wrench: wp.array2d(dtype=float),
    added: wp.array(dtype=float),
    linear: wp.array(dtype=float),
    quadratic: wp.array(dtype=float),
    xfrc: wp.array2d(dtype=wp.spatial_vector),
    body: int,
    motor_count: int,
    buoyancy: float,
    cb: wp.vec3,
):
    env, b = wp.tid()
    if b != body:
        xfrc[env, b] = wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return
    rot = xmat[env, body]
    relative = wp.transpose(rot) * (
        wp.vec3(qvel[env, 0], qvel[env, 1], qvel[env, 2])
        - wp.vec3(current[env, 0], current[env, 1], current[env, 2])
    )
    omega = wp.vec3(qvel[env, 3], qvel[env, 4], qvel[env, 5])
    momentum = wp.vec3(added[0] * relative[0], added[1] * relative[1], added[2] * relative[2])
    angular_momentum = wp.vec3(added[3] * omega[0], added[4] * omega[1], added[5] * omega[2])
    convective = wp.cross(omega, relative)
    # Equivalent to the pinned upstream m2c(M_A, nu_relative) @ nu_relative.
    force = -wp.cross(omega, momentum) + wp.vec3(
        added[0] * convective[0], added[1] * convective[1], added[2] * convective[2]
    )
    torque = -wp.cross(relative, momentum) - wp.cross(omega, angular_momentum)
    for i in range(3):
        force[i] += (
            -linear[i] * relative[i]
            - quadratic[i] * wp.abs(relative[i]) * relative[i]
            + command_wrench[env, i]
        )
        torque[i] += (
            -linear[i + 3] * omega[i]
            - quadratic[i + 3] * wp.abs(omega[i]) * omega[i]
            + command_wrench[env, i + 3]
        )
        for motor in range(motor_count):
            force[i] += allocation[i, motor] * thrust[env, motor]
            torque[i] += allocation[i + 3, motor] * thrust[env, motor]
    fb = wp.vec3(0.0, 0.0, buoyancy)
    force = rot * force + fb + wp.vec3(push[env, 0], push[env, 1], push[env, 2])
    torque = rot * torque + wp.cross(rot * cb, fb)
    xfrc[env, body] = wp.spatial_vector(force, torque)  # MuJoCo order: force, torque.


@wp.kernel
def _domain(
    qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float),
    half_size: wp.vec3,
    depth: float,
    nq: int,
    nv: int,
    errors: wp.array(dtype=int),
):
    env = wp.tid()
    for i in range(nq):
        if not wp.isfinite(qpos[env, i]):
            errors[env] = 1
    for i in range(nv):
        if not wp.isfinite(qvel[env, i]):
            errors[env] = 1
    rot = wp.quat_to_matrix(wp.quat(qpos[env, 4], qpos[env, 5], qpos[env, 6], qpos[env, 3]))
    extent = (
        wp.abs(rot[2, 0]) * half_size[0]
        + wp.abs(rot[2, 1]) * half_size[1]
        + wp.abs(rot[2, 2]) * half_size[2]
    )
    if qpos[env, 2] + extent >= 0.0 or qpos[env, 2] - extent <= -depth:
        errors[env] = 2


class MjWarpROV:
    def __init__(self, cfg: ROVCfg, num_envs: int = 1, device: str = "cuda:0"):
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        if cfg.actuation_model not in ("benzon2022_t200", "piecewise_static"):
            raise ValueError(f"Unsupported actuator model: {cfg.actuation_model}")
        wp.init()
        self.cfg, self.num_envs, self.device = cfg, num_envs, device
        self.reader = CpuROV(cfg)
        self.cpu_model = self.reader.model
        self.body_id = self.reader.body_id
        self.rail_actuator_id = self.reader.rail_actuator_id
        self.rail_qpos_id = self.reader.rail_qpos_id
        self.motor_count = len(cfg.thrusters)
        with wp.ScopedDevice(device):
            self.model = mjw.put_model(self.cpu_model)
            self.data = mjw.make_data(self.cpu_model, nworld=num_envs)
            self.actions = wp.zeros(
                (num_envs, self.motor_count + int(cfg.moving_mass > 0)), dtype=float
            )
            self.motor_state = wp.zeros((num_envs, self.motor_count), dtype=wp.vec3)
            self.thrust = wp.zeros((num_envs, self.motor_count), dtype=float)
            self.rail_reference = wp.zeros(num_envs, dtype=float)
            self.current = wp.zeros((num_envs, 3), dtype=float)
            self.push = wp.zeros((num_envs, 3), dtype=float)
            self.wrench = wp.zeros((num_envs, 6), dtype=float)
            self.errors = wp.zeros(num_envs, dtype=int)
            self.added = wp.array(cfg.added_mass, dtype=float)
            self.linear = wp.array((*cfg.drag_linear_v, *cfg.drag_linear_w), dtype=float)
            self.quadratic = wp.array((*cfg.drag_quadratic_v, *cfg.drag_quadratic_w), dtype=float)
            self.allocation = wp.array(allocation_matrix(cfg).astype(np.float32), dtype=float)
            self.motor_model = int(cfg.actuation_model == "piecewise_static")
            self.command_knots = wp.array(
                cfg.thrust_command_knots if self.motor_model else [-1.0, 1.0], dtype=float
            )
            self.force_knots = wp.array(
                cfg.thrust_force_knots if self.motor_model else [0.0, 0.0], dtype=float
            )
            mjw.forward(self.model, self.data)
        ad, bd, cd = discrete_thruster(cfg.timestep)
        self.ad, self.bd, self.cd = wp.mat33(*ad.ravel()), wp.vec3(*bd), wp.vec3(*cd)
        self.time = 0.0
        self._current = None

    def reset(self, *, qpos=None, qvel=None):
        """Reset the full batch and all actuator memory; no selective reset implied."""
        position = (
            np.broadcast_to(
                self.cpu_model.qpos0 if qpos is None else np.asarray(qpos),
                (self.num_envs, self.cpu_model.nq),
            )
            .astype(np.float32)
            .copy()
        )
        velocity = (
            np.broadcast_to(
                np.zeros(self.cpu_model.nv) if qvel is None else np.asarray(qvel),
                (self.num_envs, self.cpu_model.nv),
            )
            .astype(np.float32)
            .copy()
        )
        if (
            not np.isfinite(position).all()
            or not np.isfinite(velocity).all()
            or not np.allclose(np.linalg.norm(position[:, 3:7], axis=1), 1.0, atol=1e-6)
        ):
            raise ValueError("Initial GPU states must be finite and have unit quaternions")
        if self.rail_qpos_id is not None:
            rail = position[:, self.rail_qpos_id]
            if np.any(rail < self.cfg.rail_range[0]) or np.any(rail > self.cfg.rail_range[1]):
                raise ValueError("Initial carriage position is outside its travel")
        with wp.ScopedDevice(self.device):
            mjw.reset_data(self.model, self.data)
            self.data.qpos.assign(position)
            self.data.qvel.assign(velocity)
            for array in (
                self.actions,
                self.motor_state,
                self.thrust,
                self.push,
                self.wrench,
                self.current,
                self.errors,
            ):
                array.zero_()
            self.rail_reference.assign(
                np.zeros(self.num_envs, dtype=np.float32)
                if self.rail_qpos_id is None
                else position[:, self.rail_qpos_id].copy()
            )
            mjw.forward(self.model, self.data)
        self.time = 0.0
        self._current = None

    def step(self, command: Command):
        u = motor_commands(command, self.cfg)
        if self.cfg.moving_mass:
            u = np.r_[u, command.rail_position]
        current = (
            self.cfg.current if command.current_world_m_s is None else command.current_world_m_s
        )
        self.step_actions(
            np.tile(u, (self.num_envs, 1)), current, command.push_world_n, command.wrench_body
        )

    def step_actions(
        self, actions, current=None, push=(0.0, 0.0, 0.0), wrench=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    ):
        cfg = self.cfg
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != self.actions.shape or not np.isfinite(actions).all():
            raise ValueError("Batched actions must match environment and actuator counts")
        current = np.broadcast_to(
            np.asarray(cfg.current if current is None else current, dtype=np.float32),
            self.current.shape,
        ).copy()
        if not np.isfinite(current).all():
            raise ValueError("Current must be finite")
        if self._current is not None and not np.array_equal(current, self._current):
            raise ValueError(
                "This published profile assumes constant current; start a new rollout to change it"
            )
        updates = []
        for target, values in ((self.current, current), (self.push, push), (self.wrench, wrench)):
            values = np.broadcast_to(np.asarray(values, dtype=np.float32), target.shape).copy()
            if not np.isfinite(values).all():
                raise ValueError("Current, push and wrench must be finite")
            updates.append((target, values))
        self.actions.assign(actions)
        self._current = current.copy()
        for target, values in updates:
            target.assign(values)
        self._advance()
        errors = self.errors.numpy()
        if np.any(errors == 1):
            raise FloatingPointError("Nonfinite dynamics state in batch")
        if np.any(errors == 2):
            raise ValueError("ROV left the fully submerged operating domain")

    def step_torch(self, actions):
        """Advance with CUDA float32 actions and return device-resident state views.

        Current and disturbances remain those configured by the last step/reset.
        Inspect the returned error flags before using failed worlds.
        """
        import torch

        if (
            not isinstance(actions, torch.Tensor)
            or actions.device.type != "cuda"
            or actions.device.index != wp.get_device(self.device).ordinal
            or actions.dtype != torch.float32
            or tuple(actions.shape) != tuple(self.actions.shape)
            or not actions.is_contiguous()
        ):
            raise ValueError("Actions must be contiguous float32 on the simulator CUDA device")
        wp.copy(self.actions, wp.from_torch(actions, dtype=wp.float32))
        self._advance()
        return self.torch_state()

    def torch_state(self):
        """Return live CUDA views; clone tensors if they must survive another step."""
        return {
            "qpos": wp.to_torch(self.data.qpos),
            "qvel": wp.to_torch(self.data.qvel),
            "thrust": wp.to_torch(self.thrust),
            "rail_reference": wp.to_torch(self.rail_reference),
            "errors": wp.to_torch(self.errors),
        }

    def reset_torch(self, mask):
        """Reset selected worlds from qpos0, preserving other worlds and their history."""
        import torch

        if (
            not isinstance(mask, torch.Tensor)
            or mask.device.type != "cuda"
            or mask.device.index != wp.get_device(self.device).ordinal
            or mask.dtype != torch.bool
            or tuple(mask.shape) != (self.num_envs,)
            or not mask.is_contiguous()
        ):
            raise ValueError("Reset mask must be contiguous bool on the simulator CUDA device")
        with wp.ScopedDevice(self.device):
            mjw.reset_data(self.model, self.data, reset=wp.from_torch(mask, dtype=wp.bool))
            for array in (self.actions, self.motor_state, self.thrust, self.push, self.wrench):
                wp.to_torch(array)[mask] = 0
            wp.to_torch(self.rail_reference)[mask] = 0
            wp.to_torch(self.errors)[mask] = 0
            mjw.forward(self.model, self.data)

    def _advance(self):
        cfg = self.cfg
        with wp.ScopedDevice(self.device):
            for _ in range(round(1 / cfg.control_hz / cfg.timestep)):
                wp.launch(
                    _motors,
                    dim=(self.num_envs, self.motor_count),
                    inputs=[
                        self.actions,
                        self.motor_state,
                        self.thrust,
                        self.ad,
                        self.bd,
                        self.cd,
                        self.motor_model,
                        self.command_knots,
                        self.force_knots,
                        len(self.command_knots),
                    ],
                )
                mjw.step1(self.model, self.data)
                if cfg.moving_mass:
                    wp.launch(
                        _rail,
                        dim=self.num_envs,
                        inputs=[
                            self.actions,
                            self.rail_reference,
                            self.data.ctrl,
                            self.data.qpos,
                            self.data.qvel,
                            self.data.xmat,
                            self.motor_count,
                            self.rail_actuator_id,
                            self.rail_qpos_id,
                            self.reader.rail_dof_id,
                            self.body_id,
                            *cfg.rail_range,
                            cfg.rail_reference_slew_rate * cfg.timestep,
                            cfg.rail_kp,
                            cfg.rail_kv,
                            cfg.moving_mass * cfg.gravity,
                            cfg.rail_max_force,
                        ],
                    )
                wp.launch(
                    _wet_mass,
                    dim=(self.num_envs, self.cpu_model.nv),
                    inputs=[
                        self.data.M,
                        self.model.M_rowadr,
                        self.model.M_rownnz,
                        self.model.M_colind,
                        self.data.xmat,
                        self.body_id,
                        self.added,
                    ],
                )
                mjw.factor_m(self.model, self.data)
                wp.launch(
                    _forces,
                    dim=(self.num_envs, self.cpu_model.nbody),
                    inputs=[
                        self.data.qvel,
                        self.data.xmat,
                        self.thrust,
                        self.allocation,
                        self.current,
                        self.push,
                        self.wrench,
                        self.added,
                        self.linear,
                        self.quadratic,
                        self.data.xfrc_applied,
                        self.body_id,
                        self.motor_count,
                        cfg.water_density * cfg.volume * cfg.gravity,
                        wp.vec3(*cfg.buoyancy_center),
                    ],
                )
                mjw.step2(self.model, self.data)
            self.errors.zero_()
            wp.launch(
                _domain,
                dim=self.num_envs,
                inputs=[
                    self.data.qpos,
                    self.data.qvel,
                    wp.vec3(*cfg.radii),
                    cfg.pool_depth,
                    self.cpu_model.nq,
                    self.cpu_model.nv,
                    self.errors,
                ],
            )
        self.time += 1 / cfg.control_hz

    def state(self, env_id=0):
        import mujoco

        reader = self.reader
        if not 0 <= env_id < self.num_envs:
            raise IndexError("GPU environment index out of bounds")
        reader.data.qpos[:] = self.data.qpos.numpy()[env_id]
        reader.data.qvel[:] = self.data.qvel.numpy()[env_id]
        mujoco.mj_kinematics(reader.model, reader.data)
        mujoco.mj_comPos(reader.model, reader.data)
        reader.time = self.time
        reader.thrust[:] = self.thrust.numpy()[env_id]
        reader.rail_reference = float(self.rail_reference.numpy()[env_id])
        if self.rail_actuator_id >= 0:
            reader.data.actuator_force[:] = self.data.actuator_force.numpy()[env_id]
        reader.check_domain()
        return reader.state()

    @property
    def position(self):
        return self.state()["position_world_m"]

    @property
    def quaternion(self):
        return self.state()["quaternion_wxyz"]

    @property
    def rail_position(self):
        return self.state()["rail_position_m"]
