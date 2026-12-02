import numpy as np
import pytest
import warp as wp

from rov_mjlab.frames import quaternion_angle_error
from rov_mjlab.params import load_config
from rov_mjlab.scenarios import Command, scenario_command
from rov_mjlab.sim.cpu_backend import CpuROV
from rov_mjlab.sim.mjlab_backend import MjWarpROV


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA device unavailable")
@pytest.mark.parametrize(
    "config", ["bluerov2_reference.yaml", "generic_rov.yaml", "thibault_rov_provisional.yaml"]
)
def test_warp_batch_matches_cpu_short_rollout(config):
    CFG = load_config("configs/" + config)
    cpu = CpuROV(CFG)
    gpu = MjWarpROV(CFG, num_envs=8)
    for _ in range(int(5.0 * CFG.control_hz)):
        command = scenario_command("forward-turn", cpu.time, CFG)
        cpu.step(command)
        gpu.step(command)
    state = gpu.state(0)
    position_error = np.linalg.norm(cpu.position - state["position_world_m"])
    angle_error = np.rad2deg(quaternion_angle_error(cpu.quaternion, state["quaternion_wxyz"]))
    assert position_error < 0.01
    assert angle_error < 0.5
    assert np.isfinite(gpu.data.qpos.numpy()).all()
    assert np.allclose(gpu.data.qpos.numpy()[0], gpu.data.qpos.numpy()[7], atol=1e-6)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA device unavailable")
def test_independent_actions_do_not_leak_between_environments():
    cfg = load_config("configs/generic_rov.yaml")
    gpu = MjWarpROV(cfg, num_envs=3)
    cpu = CpuROV(cfg)
    actions = np.array([[0.0, 0.0, 0.0], [0.4, 0.4, 0.0], [0.4, -0.4, 0.04]], dtype=np.float32)
    for _ in range(50):
        gpu.step_actions(actions)
        cpu.step(Command(0.4, 0.4))
    assert np.linalg.norm(cpu.position - gpu.state(1)["position_world_m"]) < 1e-4
    assert gpu.state(1)["position_world_m"][0] > gpu.state(0)["position_world_m"][0] + 0.01
    assert abs(gpu.state(2)["roll_pitch_yaw_rad"][2]) > 0.01


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA device unavailable")
def test_gpu_carriage_current_push_and_full_batch_reset_match_cpu():
    cfg = load_config("configs/generic_rov.yaml")
    gpu = MjWarpROV(cfg, num_envs=2)
    cpu = CpuROV(cfg)
    for k in range(80):
        command = Command(
            0.4,
            0.2,
            0.1 if k < 40 else -0.1,
            current_world_m_s=(0, 0.08, 0),
            push_world_n=(0, 3, 0) if 30 <= k < 40 else (0, 0, 0),
        )
        cpu.step(command)
        gpu.step(command)
    a, b = cpu.state(), gpu.state()
    np.testing.assert_allclose(a["position_world_m"], b["position_world_m"], atol=1e-4)
    assert a["rail_position_m"] == pytest.approx(b["rail_position_m"], abs=2e-5)
    assert a["rail_reference_m"] == pytest.approx(b["rail_reference_m"], abs=2e-5)
    assert a["rail_effort_n"] == pytest.approx(b["rail_effort_n"], abs=1e-3)
    gpu.reset()
    cpu.reset()
    assert gpu.time == 0
    assert not gpu.motor_state.numpy().any()
    assert not gpu.thrust.numpy().any()
    for _ in range(10):
        command = Command(current_world_m_s=(0.1, 0, 0))
        cpu.step(command)
        gpu.step(command)
    np.testing.assert_allclose(cpu.position, gpu.position, atol=1e-5)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA device unavailable")
def test_charlie_batched_thrusters_and_rail_match_independent_cpu():
    cfg = load_config("configs/thibault_rov_provisional.yaml")
    gpu = MjWarpROV(cfg, num_envs=3)
    cpu = [CpuROV(cfg) for _ in range(3)]
    for k in range(100):
        actions = np.array(
            [[0.0, 0.0, 0.0], [0.4, -0.6, 0.04], [-1.0 if k < 50 else 1.0, 0.2, -0.04]],
            dtype=np.float32,
        )
        gpu.step_actions(actions, current=(0, 0.08, 0))
        for index, sim in enumerate(cpu):
            sim.step(Command(*actions[index], current_world_m_s=(0, 0.08, 0)))
    for index, sim in enumerate(cpu):
        actual = gpu.state(index)
        np.testing.assert_allclose(actual["position_world_m"], sim.position, atol=1e-4)
        np.testing.assert_allclose(gpu.thrust.numpy()[index], sim.thrust, atol=1e-4)
        assert actual["rail_position_m"] == pytest.approx(sim.rail_position, abs=2e-5)
