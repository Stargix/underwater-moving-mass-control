"""Compare actual pinned FinsSim code, without installing Unity or Isaac Sim."""

import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rov_mjlab.frames import quat_inverse_rotate
from rov_mjlab.marine.fossen import added_mass_bias
from rov_mjlab.params import load_config

torch = pytest.importorskip("torch", reason="FinsSim reference check uses optional RL dependencies")
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "references/finssim/core.py"
spec = importlib.util.spec_from_file_location("finssim_reference_core", SOURCE)
upstream = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = upstream
spec.loader.exec_module(upstream)


def test_pinned_finssim_source_integrity():
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == (
        "c0a78924d1a9069379716e461418e7df64aaa1a868a9a2af43d89c29d5b92298"
    )


@pytest.mark.parametrize("seed", range(8))
def test_fluid_terms_match_finssim_at_identical_parameters(seed):
    cfg = load_config(ROOT / "configs/bluerov2_reference.yaml")
    rng = np.random.default_rng(seed)
    relative = rng.uniform(-0.6, 0.6, 6)
    rotation = Rotation.from_rotvec(rng.uniform(-0.8, 0.8, 3))
    water = rng.uniform(-0.2, 0.2, 3)
    profile = upstream.HydrodynamicsProfileCfg(
        water_density=cfg.water_density,
        gravity_magnitude=cfg.gravity,
        displaced_volume=cfg.volume,
        center_of_buoyancy_b=cfg.buoyancy_center,
        linear_damping=(*cfg.drag_linear_v, *cfg.drag_linear_w),
        quadratic_damping=(*cfg.drag_quadratic_v, *cfg.drag_quadratic_w),
        added_mass_diagonal=cfg.added_mass,
    )

    def tensor(a):
        return torch.tensor(np.asarray(a)[None, :], dtype=torch.float64)

    state = upstream.HydrodynamicsState(
        quat_w_xyzw=tensor(rotation.as_quat()),
        linear_velocity_b=tensor(relative[:3] + water),
        angular_velocity_b=tensor(relative[3:]),
        water_linear_velocity_b=tensor(water),
        water_angular_velocity_b=tensor([0, 0, 0]),
    )
    result = upstream.UnderwaterHydrodynamics(profile, 1, "cpu").compute(state, cfg.timestep)
    damping = -np.array(profile.linear_damping) * relative
    damping -= np.array(profile.quadratic_damping) * abs(relative) * relative
    convective = np.r_[np.cross(relative[3:], relative[:3]), np.zeros(3)]
    coriolis = added_mass_bias(cfg, relative) - np.array(cfg.added_mass) * convective
    np.testing.assert_allclose(result.damping_b.numpy()[0], damping, atol=1e-12)
    np.testing.assert_allclose(result.added_mass_coriolis_b.numpy()[0], coriolis, atol=1e-12)
    buoyancy_world = np.array([0, 0, cfg.water_density * cfg.volume * cfg.gravity])
    expected_body = rotation.inv().apply(buoyancy_world)
    actual_body = quat_inverse_rotate(rotation.as_quat()[[3, 0, 1, 2]], buoyancy_world)
    np.testing.assert_allclose(actual_body, expected_body, atol=1e-12)


def test_pinned_finssim_rotation_discrepancy_is_explicit_not_copied():
    """The inspected helper is not a valid rotation at nonzero inclination.

    This is a regression of a known property of this exact source revision,
    not a successful physics-validation claim for FinsSim or its other backends.
    """
    rotation = Rotation.from_euler("x", np.pi / 4)
    q = torch.tensor(rotation.as_quat()[None, :], dtype=torch.float64)
    vertical = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
    result = upstream._quat_rotate_inverse_xyzw(q, vertical).numpy()[0]
    np.testing.assert_allclose(result, [0.0, np.sqrt(0.5), 2 - np.sqrt(0.5)], atol=1e-12)
    assert np.linalg.norm(result) > 1.4
    correct = quat_inverse_rotate(rotation.as_quat()[[3, 0, 1, 2]], vertical.numpy()[0])
    assert np.linalg.norm(correct) == pytest.approx(1.0)
    np.testing.assert_allclose(correct, rotation.inv().apply([0.0, 0.0, 1.0]), atol=1e-12)
