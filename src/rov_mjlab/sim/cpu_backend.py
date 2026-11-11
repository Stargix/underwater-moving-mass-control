from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from ..marine.buoyancy import buoyancy_wrench
from ..marine.drag import drag_wrench
from ..marine.fossen import added_mass_bias, generalized_added_mass
from ..marine.thrusters import allocation_matrix, discrete_thruster, target_force
from ..model import make_model
from ..params import ROVCfg
from ..scenarios import Command, motor_commands


@dataclass(frozen=True)
class Snapshot:
    """Complete integration state, including hidden actuator memory and current."""

    config: ROVCfg
    integration: np.ndarray
    thruster_state: np.ndarray
    rail_reference: float
    current: np.ndarray | None


class CpuROV:
    """MuJoCo articulated mechanics plus Fossen inertia/damping at the hull origin.

    step1 rebuilds the dry mechanical mass. We add J.T*MA*J and refactor before
    step2 so accelerations, rail constraints and integration use wet inertia.
    """

    def __init__(self, cfg: ROVCfg):
        self.cfg = cfg
        self.model = make_model(cfg)
        self.data = mujoco.MjData(self.model)
        self.body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "rov")
        self.rail_actuator_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "rail_servo"
        )
        self.rail_qpos_id = (
            int(
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "rail")
                ]
            )
            if cfg.moving_mass
            else None
        )
        self.thrust = np.zeros(len(cfg.thrusters))
        self.rail_dof_id = (
            int(
                self.model.jnt_dofadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "rail")
                ]
            )
            if cfg.moving_mass
            else None
        )
        self.thruster_state = np.zeros((len(cfg.thrusters), 3))
        if cfg.actuation_model == "piecewise_static":
            self.ad = np.eye(3)
            self.bd = np.zeros(3)
            self.cd = np.array([1.0, 0.0, 0.0])
        else:
            self.ad, self.bd, self.cd = discrete_thruster(cfg.timestep)
        self.allocation = allocation_matrix(cfg)
        self.rail_reference = 0.0
        self.time = 0.0
        self._current = None
        mujoco.mj_forward(self.model, self.data)
        self._mass_indices = []
        for row in range(self.model.nv):
            adr = int(self.model.M_rowadr[row])
            for index in range(adr, adr + int(self.model.M_rownnz[row])):
                self._mass_indices.append((index, row, int(self.model.M_colind[index])))
        self._state_spec = mujoco.mjtState.mjSTATE_INTEGRATION

    def snapshot(self) -> Snapshot:
        integration = np.empty(mujoco.mj_stateSize(self.model, self._state_spec))
        mujoco.mj_getState(self.model, self.data, integration, self._state_spec)
        return Snapshot(
            self.cfg,
            integration,
            self.thruster_state.copy(),
            self.rail_reference,
            None if self._current is None else self._current.copy(),
        )

    def restore(self, state: Snapshot) -> None:
        if state.config != self.cfg:
            raise ValueError("Snapshot and simulator configurations differ")
        if (
            state.integration.shape != (mujoco.mj_stateSize(self.model, self._state_spec),)
            or state.thruster_state.shape != self.thruster_state.shape
            or not np.isfinite(state.integration).all()
            or not np.isfinite(state.thruster_state).all()
            or not np.isfinite(state.rail_reference)
            or (
                state.current is not None
                and (state.current.shape != (3,) or not np.isfinite(state.current).all())
            )
        ):
            raise ValueError("Invalid snapshot")
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_setState(self.model, self.data, state.integration, self._state_spec)
        self.thruster_state[:] = state.thruster_state
        if self.cfg.actuation_model == "piecewise_static":
            self.thrust[:] = self.thruster_state[:, 0]
        else:
            self.thrust[:] = self.thruster_state @ self.cd
        self.rail_reference = state.rail_reference
        self._current = None if state.current is None else state.current.copy()
        self.time = float(self.data.time)
        self._refresh_pose()
        self.check_domain()

    def reset(self, *, qpos=None, qvel=None) -> dict:
        """Start an episode with zero motor memory; restore() resumes an episode."""
        position = self.model.qpos0.copy() if qpos is None else np.asarray(qpos, dtype=float)
        velocity = np.zeros(self.model.nv) if qvel is None else np.asarray(qvel, dtype=float)
        if (
            position.shape != (self.model.nq,)
            or velocity.shape != (self.model.nv,)
            or not np.isfinite(position).all()
            or not np.isfinite(velocity).all()
            or not np.isclose(np.linalg.norm(position[3:7]), 1.0, atol=1e-8)
        ):
            raise ValueError("Initial state needs finite qpos/qvel and a unit quaternion")
        if self.rail_qpos_id is not None and not (
            self.cfg.rail_range[0] <= position[self.rail_qpos_id] <= self.cfg.rail_range[1]
        ):
            raise ValueError("Initial carriage position is outside its travel")
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = position
        self.data.qvel[:] = velocity
        self.thruster_state.fill(0)
        self.thrust.fill(0)
        self.rail_reference = self.rail_position
        self._current = None
        self.time = 0.0
        self._refresh_pose()
        self.check_domain()
        return self.state()

    def _refresh_pose(self):
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    @property
    def position(self):
        return self.data.xpos[self.body_id].copy()

    @property
    def quaternion(self):
        return self.data.xquat[self.body_id].copy()

    @property
    def rail_position(self):
        return float(self.data.qpos[self.rail_qpos_id]) if self.rail_qpos_id is not None else 0.0

    def jacobian_body(self):
        jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        mujoco.mj_jacBody(self.model, self.data, jp, jr, self.body_id)
        rotation = self.data.xmat[self.body_id].reshape(3, 3)
        return np.vstack([rotation.T @ jp, rotation.T @ jr])

    def body_velocity_world(self):
        rotation = self.data.xmat[self.body_id].reshape(3, 3)
        nu = self.jacobian_body() @ self.data.qvel
        return rotation @ nu[:3], rotation @ nu[3:]

    def _prepare(self, command: Command):
        mujoco.mj_step1(self.model, self.data)
        jac = self.jacobian_body()
        wet_mass = generalized_added_mass(self.cfg, jac)
        for address, row, col in self._mass_indices:
            self.data.M[address] += wet_mass[row, col]
        mujoco.mj_factorM(self.model, self.data)
        rotation = self.data.xmat[self.body_id].reshape(3, 3)
        nu = jac @ self.data.qvel
        current = np.asarray(
            self.cfg.current if command.current_world_m_s is None else command.current_world_m_s
        )
        if current.shape != (3,) or not np.isfinite(current).all():
            raise ValueError("Current must be a finite world-frame velocity")
        if self._current is None:
            self._current = current.copy()
        elif not np.array_equal(current, self._current):
            raise ValueError(
                "This published profile assumes constant current; start a new rollout to change it"
            )
        relative = nu.copy()
        relative[:3] -= rotation.T @ current
        fa = added_mass_bias(self.cfg, relative)
        f_drag, t_drag = drag_wrench(
            self.cfg, self.quaternion, rotation @ nu[:3], rotation @ nu[3:], current
        )
        motor_wrench = self.allocation @ self.thrust + np.asarray(command.wrench_body)
        fb, tb = buoyancy_wrench(self.cfg, self.quaternion)
        force = fb + f_drag + rotation @ (fa[:3] + motor_wrench[:3]) + command.push_world_n
        torque = t_drag + rotation @ (fa[3:] + motor_wrench[3:])
        torque += tb
        self.data.xfrc_applied.fill(0)
        self.data.xfrc_applied[self.body_id] = np.r_[force, torque]
        if self.rail_actuator_id >= 0:
            # Joint-only gravity compensation; hull/weight gravity remains enabled.
            gravity_joint = self.cfg.moving_mass * self.cfg.gravity * rotation[2, 0]
            effort = self.cfg.rail_kp * (self.rail_reference - self.rail_position)
            effort -= self.cfg.rail_kv * self.data.qvel[self.rail_dof_id]
            self.data.ctrl[self.rail_actuator_id] = np.clip(
                effort + gravity_joint, -self.cfg.rail_max_force, self.cfg.rail_max_force
            )

    def step(self, command: Command):
        targets = target_force(motor_commands(command, self.cfg), self.cfg)
        current = np.asarray(
            self.cfg.current if command.current_world_m_s is None else command.current_world_m_s
        )
        if self._current is not None and not np.array_equal(current, self._current):
            raise ValueError("This published profile requires constant current within a rollout")
        self.check_domain()
        previous_time = float(self.data.time)
        warnings = self.data.warning.number.copy()
        for _ in range(round(1 / self.cfg.control_hz / self.cfg.timestep)):
            if self.cfg.actuation_model == "piecewise_static":
                self.thruster_state[:, 0] = targets
                self.thrust[:] = targets
            else:
                self.thruster_state = self.thruster_state @ self.ad.T + targets[:, None] * self.bd
                self.thrust[:] = self.thruster_state @ self.cd
            if self.cfg.moving_mass:
                speed_step = self.cfg.rail_reference_slew_rate * self.cfg.timestep
                target = np.clip(command.rail_position, *self.cfg.rail_range)
                self.rail_reference += float(
                    np.clip(target - self.rail_reference, -speed_step, speed_step)
                )
            self._prepare(command)
            mujoco.mj_step2(self.model, self.data)
        self.time = float(self.data.time)
        # mj_step2 integrates qpos after the position stage. Refresh pose for logging.
        self._refresh_pose()
        if not np.isclose(self.time - previous_time, 1 / self.cfg.control_hz, atol=1e-10):
            raise FloatingPointError("MuJoCo reset time during integration")
        if np.any(self.data.warning.number > warnings):
            raise FloatingPointError("MuJoCo reported an integration warning")
        self.check_domain()

    def check_domain(self):
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise FloatingPointError("Nonfinite dynamics state")
        rotation = self.data.xmat[self.body_id].reshape(3, 3)
        z_extent = np.abs(rotation[2]) @ np.asarray(self.cfg.radii)
        if self.position[2] + z_extent >= 0 or self.position[2] - z_extent <= -self.cfg.pool_depth:
            raise ValueError("ROV left the fully submerged operating domain")

    def state(self):
        vel, omega = self.body_velocity_world()
        q = self.quaternion
        w, x, y, z = q
        rpy = np.array(
            [
                np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
                np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)),
                np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
            ]
        )
        return {
            "time_s": self.time,
            "position_world_m": self.position,
            "quaternion_wxyz": q,
            "linear_velocity_world_m_s": vel,
            "angular_velocity_world_rad_s": omega,
            "roll_pitch_yaw_rad": rpy,
            "rail_position_m": self.rail_position,
            "rail_velocity_m_s": (
                float(self.data.qvel[self.rail_dof_id]) if self.rail_dof_id is not None else 0.0
            ),
            "rail_reference_m": self.rail_reference,
            "rail_effort_n": (
                float(self.data.actuator_force[self.rail_actuator_id])
                if self.rail_actuator_id >= 0
                else 0.0
            ),
            "thrust_n": self.thrust.copy(),
        }
