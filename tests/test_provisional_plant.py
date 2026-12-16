"""Checks specific to the provisional two-U2-motor Charlie profile."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rov_mjlab.params import load_config
from rov_mjlab.scenarios import Command
from rov_mjlab.sim.cpu_backend import CpuROV


def advance(sim, seconds, command):
    for _ in range(round(seconds * sim.cfg.control_hz)):
        sim.step(command)
    return sim.state()


def rotation(state):
    return Rotation.from_quat(state["quaternion_wxyz"][[1, 2, 3, 0]])


@pytest.fixture
def charlie():
    return load_config("configs/thibault_rov_provisional.yaml")


def test_u2_profile_moves_forward_and_turns_in_both_directions(charlie):
    forward = CpuROV(charlie)
    assert advance(forward, 1, Command(left=0.4, right=0.4))["position_world_m"][0] > 0.03

    # Equal and opposite thrust needs unequal commands for the asymmetric U2 map.
    for sign in (-1, 1):
        turning = CpuROV(charlie)
        left_force = -3.0 * sign
        right_force = 3.0 * sign
        commands = [f / (10.79 if f > 0 else 9.81) for f in (left_force, right_force)]
        state = advance(turning, 1, Command(left=commands[0], right=commands[1]))
        assert sign * rotation(state).as_euler("ZYX")[0] > 0.03


def test_rail_endpoints_reversal_and_pitch_converge_for_charlie(charlie):
    states = []
    for dt in (charlie.timestep, charlie.timestep * 0.5):
        sim = CpuROV(replace(charlie, timestep=dt))
        endpoints = []
        for target in reversed(charlie.rail_range):
            state = advance(sim, 9, Command(rail_position=target))
            carriage = state["rail_position_m"]
            pitch = rotation(state).as_euler("ZYX")[1]
            assert abs(carriage - target) < 0.003
            assert np.sign(target) * pitch > 0.05
            endpoints.append([carriage, pitch])
        states.append(endpoints)
    np.testing.assert_allclose(states[0], states[1], atol=0.003, rtol=0)


def test_forward_thrust_with_nose_down_has_lower_vertical_response(charlie):
    # A positive pitch about body +Y points local +X down.
    quat = Rotation.from_euler("y", 0.2).as_quat()[[3, 0, 1, 2]]
    responses = []
    for thrust in (0.0, 0.5):
        sim = CpuROV(charlie)
        qpos = sim.data.qpos.copy()
        qpos[3:7] = quat
        sim.reset(qpos=qpos)
        state = advance(sim, 0.25, Command(left=thrust, right=thrust))
        responses.append(state["position_world_m"][2])
    assert responses[1] < responses[0]
