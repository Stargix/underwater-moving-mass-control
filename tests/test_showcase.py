import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from rov_mjlab.params import load_config
from rov_mjlab.scenarios import scenario_command
from rov_mjlab.showcase import PERIOD, phase_at
from rov_mjlab.sim.cpu_backend import CpuROV
from rov_mjlab.viewer import reframe_camera, view_origin
from rov_mjlab.visuals import assembly_parts, t200_mesh

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs/generic_rov.yaml")


def test_camera_target_is_not_translated_twice():
    class Camera:
        def __init__(self):
            self._position = np.array([3.0, 3.0, 3.0])
            self.look_at = np.zeros(3)

        @property
        def position(self):
            return self._position

        @position.setter
        def position(self, value):
            value = np.asarray(value)
            self.look_at = np.asarray(self.look_at) + value - self._position
            self._position = value

    camera = Camera()
    position = np.array([0, 0, -3.0])
    reframe_camera(camera, position)
    np.testing.assert_allclose(camera.look_at, position)
    delta = np.array([0.2, -0.1, -0.3])
    reframe_camera(camera, position + delta)
    np.testing.assert_allclose(camera.look_at, position + delta)
    np.testing.assert_allclose(camera.position, position + delta + [0.80, -1, 0.65])


def test_following_origin_keeps_robot_centered_without_mutating_physics():
    origin = np.array([0.0, 0.0, -3.0])
    points = np.array([[0, 0, -3.0], [0.3, -0.1, -3.2], [2.5, 1, -4.0]])
    original = points.copy()
    landmark = np.array([1.0, 1.0, -5.0])
    for position in points:
        origin = view_origin(position, origin, True)
        np.testing.assert_array_equal(position - origin, np.zeros(3))
        # Transforming scene coordinates preserves every physical relative offset.
        np.testing.assert_allclose((landmark - origin) - (position - origin), landmark - position)
    frozen = view_origin(points[-1], origin, False)
    np.testing.assert_array_equal(view_origin(points[-1] + 1, frozen, False), frozen)
    np.testing.assert_array_equal(points, original)


def test_public_mesh_hash_scale_and_motor_count():
    manifest = json.loads((ROOT / "docs/source_manifest.json").read_text())["visual_t200"]
    assert (
        hashlib.sha256((ROOT / manifest["local_path"]).read_bytes()).hexdigest()
        == manifest["sha256"]
    )
    mesh = t200_mesh()
    np.testing.assert_allclose(mesh.extents, [0.096583824, 0.097291908, 0.112679092], atol=0.001)
    assert len(mesh.faces) == 6000
    lod = manifest["display_lod"]
    assert hashlib.sha256((ROOT / lod["local_path"]).read_bytes()).hexdigest() == lod["sha256"]
    parts = assembly_parts(CFG)
    names = {p.name for p in parts}
    assert len([name for name in names if name.startswith("thruster_")]) == 2
    assert not names.intersection(
        {"pressure_tube", "battery", "electronics", "camera", "end_window_-1", "end_window_1"}
    )
    assert max(abs(x) for x in CFG.rail_range) + CFG.moving_dimensions[0] / 2 < CFG.radii[0]
    assert CFG.moving_mass / np.prod(CFG.moving_dimensions) == pytest.approx(7850, rel=0.01)


def test_continuous_showcase_phases_and_actuator_limits():
    assert PERIOD == 120
    assert phase_at(0)[2][1] == phase_at(PERIOD)[2][1]
    sim = CpuROV(CFG)
    state = sim.state()
    for t in np.arange(0, 3 * PERIOD, 0.25):
        cmd = scenario_command("showcase", t, CFG, state)
        assert -1 <= cmd.left <= 1 and -1 <= cmd.right <= 1
        assert CFG.rail_range[0] <= cmd.rail_position <= CFG.rail_range[1]
        assert cmd.wrench_body == (0, 0, 0, 0, 0, 0)
        assert cmd.push_world_n == (0, 0, 0)
        assert cmd.current_world_m_s is None
    with pytest.raises(ValueError, match="current simulated state"):
        scenario_command("showcase", 0, CFG)
    with pytest.raises(ValueError, match="two-thruster"):
        scenario_command("showcase", 0, replace(CFG, moving_mass=0), state)


def test_showcase_two_cycles_remain_submerged_and_demonstrate_motion():
    sim = CpuROV(CFG)
    states = []
    for _ in range(2 * PERIOD * int(CFG.control_hz)):
        sim.step(scenario_command("showcase", sim.time, CFG, sim.state()))
        if round(sim.time * CFG.control_hz) % 25 == 0:
            states.append(sim.state())
    assert sim.time == pytest.approx(2 * PERIOD, abs=1e-6)
    rail = np.array([s["rail_position_m"] for s in states])
    pitch = np.array([s["roll_pitch_yaw_rad"][1] for s in states])
    depth = np.array([-s["position_world_m"][2] for s in states])
    forces = np.array([s["thrust_n"] for s in states])
    assert rail.max() > 0.17 and rail.min() < -0.17
    assert pitch.max() > 0.3 and pitch.min() < -0.3
    assert depth.max() - depth.min() > 0.5
    assert 0.5 < depth.min() < depth.max() < CFG.pool_depth - 0.5
    assert (forces[:, 0] * forces[:, 1] < -0.5).any()  # counter-rotating motors
    assert (forces.sum(axis=1) < -4).any()  # true reverse propulsion
