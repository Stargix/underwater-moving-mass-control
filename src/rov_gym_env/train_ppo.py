"""Train and evaluate a continuous-action PPO policy on a MuJoCo benchmark.

Run from the repository root:
    uv run python src/rov_gym_env/train_ppo.py --total-timesteps 10000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rov_gym_env import ROVTrajectoryEnv
from rov_mjlab.params import load_config
from rov_mjlab.references import MANEUVER_BENCHMARK_CASES, make_maneuver_benchmark

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "thibault_rov_provisional.yaml"


def checkpoint_filename(
    case: str,
    total_timesteps: int,
    *,
    learning_rate: float,
    gamma: float,
    seed: int,
    n_steps: int,
    batch_size: int,
) -> str:
    return (
        f"ppo_{case}_steps{total_timesteps}_lr{learning_rate:g}"
        f"_gamma{gamma:g}_seed{seed}_nsteps{n_steps}_batch{batch_size}.zip"
    )


def train(args: argparse.Namespace) -> Path:
    torch.manual_seed(args.seed)
    config = load_config(args.config)
    reference = make_maneuver_benchmark(args.case, config.initial_position)
    training_env = Monitor(
        ROVTrajectoryEnv(
            reference=reference,
            config_path=args.config,
            max_episode_steps=args.max_episode_steps,
        )
    )
    model = PPO(
        "MlpPolicy",
        training_env,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        seed=args.seed,
        policy_kwargs={"net_arch": [64, 64]},
        verbose=1,
        device="cpu",
    )
    model.learn(total_timesteps=args.total_timesteps)
    training_env.close()

    save_path = args.save_controller or (
        ROOT
        / "outputs"
        / "controllers"
        / checkpoint_filename(
            args.case,
            args.total_timesteps,
            learning_rate=args.learning_rate,
            gamma=args.gamma,
            seed=args.seed,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
        )
    )
    save_path = Path(save_path)
    if save_path.suffix.lower() != ".zip":
        save_path = save_path.with_suffix(".zip") if save_path.suffix else Path(f"{save_path}.zip")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(save_path))
    print(f"Saved PPO policy: {save_path}")

    evaluation_env = ROVTrajectoryEnv(
        reference=reference,
        config_path=args.config,
        max_episode_steps=args.max_episode_steps,
    )
    observation, _ = evaluation_env.reset(seed=args.seed + 1)
    total_reward = 0.0
    while True:
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, info = evaluation_env.step(action)
        total_reward += reward
        if terminated or truncated:
            break
    print(
        f"Greedy evaluation: reward={total_reward:.2f}, "
        f"final_error={info['distance_to_trajectory']:.3f} m"
    )
    evaluation_env.close()
    return save_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=MANEUVER_BENCHMARK_CASES, default="depth-only")
    parser.add_argument("--total-timesteps", type=int, default=10000)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-steps", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-episode-steps", type=int)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--save-controller", type=Path)
    args = parser.parse_args()

    if args.total_timesteps < 1:
        parser.error("--total-timesteps must be positive")
    if args.n_steps < 2:
        parser.error("--n-steps must be at least 2")
    if args.batch_size < 2 or args.batch_size > args.n_steps:
        parser.error("--batch-size must be between 2 and --n-steps")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0.0:
        parser.error("--learning-rate must be positive and finite")
    if not 0.0 <= args.gamma <= 1.0:
        parser.error("--gamma must be in [0, 1]")
    if args.max_episode_steps is not None and args.max_episode_steps < 1:
        parser.error("--max-episode-steps must be positive")

    train(args)


if __name__ == "__main__":
    main()
