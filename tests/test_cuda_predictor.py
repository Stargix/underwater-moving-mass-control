import numpy as np
import pytest
import torch

from rov_mjlab.controllers.cuda_predictor import reduced_step
from rov_mjlab.controllers.mpc_predictor import ReducedPredictor
from rov_mjlab.params import load_config


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("lag", [0.0, 0.1751145493])
def test_cuda_predictor_matches_cpu_across_batch_and_stops(lag):
    cfg = load_config("configs/thibault_rov_provisional.yaml")
    rng = np.random.default_rng(42)
    state = rng.normal(0, .08, (256, 12))
    state[:, 10:12] = rng.uniform(-.07, .07, (256, 2))
    state[:2, 10:12] = [[.07, .07], [-.07, -.07]]
    action = rng.uniform(-1, 1, (256, 3))
    reference = ReducedPredictor(cfg, rail_lag_s=lag).step(state, action, .2)
    actual = reduced_step(torch.tensor(state, device="cuda", dtype=torch.float64),
                          torch.tensor(action, device="cuda", dtype=torch.float64), cfg, .2, lag)
    np.testing.assert_allclose(actual.cpu().numpy(), reference, atol=2e-10, rtol=2e-10)
