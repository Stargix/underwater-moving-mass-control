from dataclasses import replace

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rov_mjlab.params import load_config
from rov_mjlab.scenarios import Command
from rov_mjlab.sim.cpu_backend import CpuROV
from rov_mjlab.verification import carriage_acceleration, carriage_matrices, wet_kinetic_energy

CFG = load_config("configs/generic_rov.yaml")


@pytest.mark.parametrize("seed", range(12))
def test_articulated_acceleration_against_independent_lagrangian_equations(seed):
    rng = np.random.default_rng(seed)
    sim = CpuROV(CFG)
    rotation = Rotation.from_rotvec(rng.uniform(-0.5, 0.5, 3)).as_matrix()
    nu = rng.uniform(-0.5, 0.5, 6)
    s, speed = rng.uniform(-0.12, 0.12), rng.uniform(-0.08, 0.08)
    qpos, qvel = sim.data.qpos.copy(), sim.data.qvel.copy()
    mujoco.mju_mat2Quat(qpos[3:7], rotation.ravel())
    qpos[7] = s
    qvel[:] = np.r_[rotation @ nu[:3], nu[3:], speed]
    sim.reset(qpos=qpos, qvel=qvel)
    sim.rail_reference = rng.uniform(-0.12, 0.12)
    wrench = rng.uniform(-2, 2, 6)
    current = rng.uniform(-0.2, 0.2, 3)
    sim._prepare(Command(wrench_body=tuple(wrench), current_world_m_s=tuple(current)))
    mujoco.mj_fwdActuation(sim.model, sim.data)
    mujoco.mj_fwdAcceleration(sim.model, sim.data)
    mujoco.mj_fwdConstraint(sim.model, sim.data)
    effort = sim.data.actuator_force[sim.rail_actuator_id]
    expected = carriage_acceleration(CFG, rotation, nu, s, speed, effort, wrench, current)
    actual = np.r_[rotation.T @ sim.data.qacc[:3] - np.cross(nu[3:], nu[:3]), sim.data.qacc[3:]]
    np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=2e-11)
    mass, _ = carriage_matrices(CFG, s)
    dry = np.zeros((7, 7))
    mujoco.mj_fullM(sim.model, sim.data, dry)
    jac = np.zeros((7, 7))
    jac[:6] = sim.jacobian_body()
    jac[6, 6] = 1
    wet = mass.copy()
    wet[:6, :6] += np.diag(CFG.added_mass)
    np.testing.assert_allclose(dry, jac.T @ wet @ jac, atol=1e-12)


def _energy_drift(dt):
    cfg = replace(
        CFG,
        timestep=dt,
        gravity=0.0,
        rail_kp=0.0,
        rail_kv=0.0,
        drag_linear_v=(0.0,) * 3,
        drag_quadratic_v=(0.0,) * 3,
        drag_linear_w=(0.0,) * 3,
        drag_quadratic_w=(0.0,) * 3,
    )
    sim = CpuROV(cfg)
    qvel = np.array([0.2, -0.15, 0.1, 0.08, -0.12, 0.1, 0.025])
    sim.reset(qvel=qvel)
    energies = []
    for _ in range(51):
        nu = sim.jacobian_body() @ sim.data.qvel
        energies.append(wet_kinetic_energy(cfg, nu, sim.rail_position, sim.data.qvel[6]))
        sim.step(Command())
    assert abs(sim.rail_position) < 0.15  # no contact with stops in the ideal energy check
    return max(abs(np.array(energies) / energies[0] - 1))


def test_ideal_wet_energy_conservation_converges_with_timestep():
    coarse, fine = _energy_drift(0.002), _energy_drift(0.001)
    assert coarse < 0.002
    assert fine < 0.7 * coarse


def test_snapshot_replays_motor_and_carriage_memory_exactly():
    sim = CpuROV(CFG)
    for _ in range(15):
        sim.step(Command(0.6, -0.3, 0.12, current_world_m_s=(0.1, 0.0, 0.0)))
    checkpoint = sim.snapshot()
    for _ in range(20):
        sim.step(Command(-0.2, 0.5, -0.08, current_world_m_s=(0.1, 0.0, 0.0)))
    expected = sim.snapshot()
    sim.restore(checkpoint)
    for _ in range(20):
        sim.step(Command(-0.2, 0.5, -0.08, current_world_m_s=(0.1, 0.0, 0.0)))
    np.testing.assert_array_equal(sim.snapshot().integration, expected.integration)
    np.testing.assert_array_equal(sim.thruster_state, expected.thruster_state)
    sim.reset()
    assert sim.time == 0.0
    assert not sim.thruster_state.any()
    sim.step(Command(current_world_m_s=(0.0, 0.1, 0.0)))


def test_reject_current_change_before_advancing_actuators():
    sim = CpuROV(CFG)
    sim.step(Command(current_world_m_s=(0.1, 0.0, 0.0)))
    before = sim.snapshot()
    with pytest.raises(ValueError, match="constant current"):
        sim.step(Command(1, 1, 0.18, current_world_m_s=(0.2, 0.0, 0.0)))
    np.testing.assert_array_equal(before.integration, sim.snapshot().integration)
    np.testing.assert_array_equal(before.thruster_state, sim.thruster_state)


@pytest.mark.parametrize(
    "kw",
    [
        {"rail_position": np.nan},
        {"push_world_n": (0, np.inf, 0)},
        {"wrench_body": (0, 0)},
        {"current_world_m_s": (np.nan, 0, 0)},
    ],
)
def test_reject_nonfinite_or_malformed_commands(kw):
    with pytest.raises(ValueError):
        Command(**kw)
