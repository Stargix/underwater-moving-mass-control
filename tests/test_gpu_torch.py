import numpy as np
import pytest
import torch
import warp as wp

from rov_mjlab.params import load_config
from rov_mjlab.sim.mjlab_backend import MjWarpROV


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA device unavailable")
def test_device_actions_and_selective_reset_preserve_other_world():
    cfg = load_config("configs/thibault_rov_provisional.yaml")
    gpu = MjWarpROV(cfg, num_envs=2)
    actions = torch.tensor([[0.6, 0.3, 0.04], [0.4, 0.4, -0.03]], device="cuda")
    for _ in range(20):
        state = gpu.step_torch(actions)
    assert state["qpos"].is_cuda
    other_position = state["qpos"][1].clone()
    other_thrust = state["thrust"][1].clone()
    gpu.reset_torch(torch.tensor([True, False], device="cuda"))
    state = gpu.torch_state()
    np.testing.assert_allclose(state["qpos"][0].cpu().numpy(), gpu.cpu_model.qpos0, atol=1e-6)
    torch.testing.assert_close(state["qpos"][1], other_position)
    torch.testing.assert_close(state["thrust"][1], other_thrust)
    assert torch.count_nonzero(state["thrust"][0]) == 0
    gpu.step_torch(actions)
