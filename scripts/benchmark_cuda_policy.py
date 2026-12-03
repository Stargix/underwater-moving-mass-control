"""Measure CUDA simulator and a small policy together, including partial resets."""

import argparse
import time

import torch

from rov_mjlab.params import load_config
from rov_mjlab.sim.mjlab_backend import MjWarpROV


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    sim = MjWarpROV(load_config("configs/thibault_rov_provisional.yaml"), args.num_envs)
    policy = torch.nn.Sequential(
        torch.nn.Linear(sim.cpu_model.nq + sim.cpu_model.nv, 64),
        torch.nn.Tanh(),
        torch.nn.Linear(64, 3),
        torch.nn.Tanh(),
    ).cuda()
    with torch.no_grad():
        torch.nn.init.zeros_(policy[-2].weight)
        torch.nn.init.zeros_(policy[-2].bias)

    def step(index):
        state = sim.torch_state()
        observations = torch.cat((state["qpos"], state["qvel"]), dim=1)
        actions = policy(observations)
        actions[:, 2] *= 0.07
        state = sim.step_torch(actions.contiguous())
        if index % 50 == 0:
            mask = torch.arange(args.num_envs, device="cuda") % 4 == (index // 50) % 4
            sim.reset_torch(mask)
        return state

    with torch.no_grad():
        for i in range(5):
            step(i)
        torch.cuda.synchronize()
        started = time.perf_counter()
        for i in range(args.steps):
            state = step(i)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
    print(f"{args.num_envs * args.steps / elapsed:.1f} transitions/s")
    print(f"errors in final batch: {torch.count_nonzero(state['errors']).item()}")


if __name__ == "__main__":
    main()
