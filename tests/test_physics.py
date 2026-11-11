from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest
from scipy.signal import TransferFunction

from rov_mjlab._vendor.fossen_gnc import Rzyx
from rov_mjlab.marine.thrusters import discrete_thruster, target_force
from rov_mjlab.params import load_config
from rov_mjlab.scenarios import Command
from rov_mjlab.sim.cpu_backend import CpuROV
from rov_mjlab.validation import H6, H, reference_report, reference_rhs

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs/bluerov2_reference.yaml")


def test_acceleration_includes_published_added_mass():
    sim = CpuROV(CFG)
    sim._prepare(Command(wrench_body=(10.0, 0.0, 0.0, 0.0, 0.0, 0.0)))
    mujoco.mj_fwdActuation(sim.model, sim.data)
    mujoco.mj_fwdAcceleration(sim.model, sim.data)
    mujoco.mj_fwdConstraint(sim.model, sim.data)
    assert sim.data.qacc[0] == pytest.approx(10 / (13.5 + 6.36), abs=1e-12)
    assert sim.data.qacc[2] == pytest.approx(
        (0.0134 * 1000 - 13.5) * 9.82 / (13.5 + 18.68), abs=1e-12
    )


@pytest.mark.parametrize("seed", range(6))
def test_random_6dof_acceleration_matches_independent_fossen(seed):
    rng = np.random.default_rng(seed)
    eta = np.r_[0.0, 0.0, 3.0, rng.uniform(-0.4, 0.4, 3)]
    nu = rng.uniform(-0.4, 0.4, 6)
    current = rng.uniform(-0.2, 0.2, 3)
    wrench = rng.uniform(-2, 2, 6)
    rot = np.diag(H) @ Rzyx(*eta[3:]) @ np.diag(H)
    sim = CpuROV(CFG)
    sim.data.qpos[:3] = H * eta[:3]
    mujoco.mju_mat2Quat(sim.data.qpos[3:7], rot.reshape(-1))
    sim.data.qvel[:3] = rot @ (H6 * nu)[:3]
    sim.data.qvel[3:6] = (H6 * nu)[3:]
    sim._prepare(Command(wrench_body=tuple(wrench), current_world_m_s=tuple(current)))
    mujoco.mj_fwdActuation(sim.model, sim.data)
    mujoco.mj_fwdAcceleration(sim.model, sim.data)
    mujoco.mj_fwdConstraint(sim.model, sim.data)
    expected = H6 * reference_rhs(CFG, np.r_[eta, nu], wrench, current)[6:]
    actual = np.r_[
        rot.T @ sim.data.qacc[:3] - np.cross((H6 * nu)[3:], (H6 * nu)[:3]), sim.data.qacc[3:6]
    ]
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-12)


def test_five_second_rollout_and_timestep_convergence():
    assert reference_report(CFG)["passed"]


def test_neutral_rest_equilibrium_without_fake_gravity_compensation():
    sim = CpuROV(replace(CFG, volume=CFG.mass / CFG.water_density))
    start = sim.position
    for _ in range(5 * 50):
        sim.step(Command())
    assert np.linalg.norm(sim.position - start) < 1e-10


def test_published_thruster_transfer_function_against_scipy():
    ad, bd, cd = discrete_thruster(0.002)
    oracle = TransferFunction([6136, 108700], [1, 89, 9258, 108700]).to_ss().to_discrete(0.002)
    # Compare impulse Markov parameters; state coordinates may differ.
    for steps in range(1, 8):
        actual = cd @ np.linalg.matrix_power(ad, steps - 1) @ bd
        expected = (oracle.C @ np.linalg.matrix_power(oracle.A, steps - 1) @ oracle.B).item()
        assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert target_force(1.0) == pytest.approx(30.4)
    assert target_force(-1.0) == pytest.approx(-30.4)


def test_moving_mass_is_articulated_and_not_extra_vehicle_mass():
    cfg = load_config(ROOT / "configs/generic_rov.yaml")
    sim = CpuROV(cfg)
    assert sim.model.body_mass.sum() == pytest.approx(CFG.mass)
    for _ in range(3 * 50):
        sim.step(Command(rail_position=0.08))
    assert abs(sim.rail_position - 0.08) < 0.005
    assert sim.state()["roll_pitch_yaw_rad"][1] > 0.01
    for _ in range(4 * 50):
        sim.step(Command())
    assert abs(sim.rail_position) < 0.005
    assert abs(sim.data.actuator_force[sim.rail_actuator_id]) <= cfg.rail_max_force + 1e-9


def test_domain_exit_is_reported_instead_of_applying_buoyancy_in_air():
    sim = CpuROV(CFG)
    sim.data.qpos[2] = -0.05
    with pytest.raises(ValueError, match="submerged"):
        sim.step(Command())


def test_upstream_source_has_not_been_modified():
    import hashlib
    import json

    manifest = json.loads((ROOT / "docs/source_manifest.json").read_text())
    assert (
        hashlib.sha256((ROOT / manifest["pvs"]["local_path"]).read_bytes()).hexdigest()
        == manifest["pvs"]["sha256"]
    )


def test_time_varying_current_is_not_silently_treated_as_constant():
    sim = CpuROV(CFG)
    sim.step(Command(current_world_m_s=(0.1, 0.0, 0.0)))
    with pytest.raises(ValueError, match="constant current"):
        sim.step(Command(current_world_m_s=(0.2, 0.0, 0.0)))
