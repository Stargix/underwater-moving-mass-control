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
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rov_gym_env import ROVTrajectoryEnv
from rov_gym_env.training_progress import TrainingProgressPlot
from rov_mjlab.params import load_config
from rov_mjlab.references import MANEUVER_BENCHMARK_CASES, make_maneuver_benchmark

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "thibault_rov_provisional.yaml"


def training_plot_title(args: argparse.Namespace, device: str) -> str:
    return (
        f"PPO training | case={args.case} | timesteps={args.total_timesteps} "
        f"| lr={args.learning_rate:g} | gamma={args.gamma:g} "
        f"| seed={args.seed} | n_steps={args.n_steps} "
        f"| batch_size={args.batch_size} | device={device}"
    )


class TrainingProgressCallback(BaseCallback):
    """Plot completed-episode rewards and lengths while PPO learns."""

    def __init__(
        self,
        title: str,
        *,
        update_interval: int = 250,
        enabled: bool = True,
    ):
        super().__init__(verbose=0)
        if update_interval < 1:
            raise ValueError("update_interval must be positive")
        self.progress_plot = TrainingProgressPlot(
            title,
            update_interval=update_interval,
            enabled=enabled,
        )
        self.update_interval = update_interval
        self._last_plot_timestep = 0

    def _on_training_start(self) -> None:
        self.progress_plot.start()

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            episode = info.get("episode")
            if episode is not None:
                self.progress_plot.add_episode(episode["r"], episode["l"])

        if (
            self.progress_plot.enabled
            and self.num_timesteps - self._last_plot_timestep >= self.update_interval
        ):
            self.progress_plot.refresh(
                f"progress: {self.num_timesteps:,} timesteps",
                force=True,
            )
            self._last_plot_timestep = self.num_timesteps
        return True

    def _on_training_end(self) -> None:
        self.progress_plot.refresh(
            f"progress: {self.num_timesteps:,} timesteps",
            force=True,
        )

    def show_final(self) -> None:
        self.progress_plot.show_final()


def checkpoint_filename(
    case: str,
    total_timesteps: int,
    *,
    device: str,
    learning_rate: float,
    gamma: float,
    seed: int,
    n_steps: int,
    batch_size: int,
) -> str:
    return (
        f"ppo_{case}_steps{total_timesteps}_lr{learning_rate:g}"
        f"_gamma{gamma:g}_seed{seed}_nsteps{n_steps}_batch{batch_size}"
        f"_{device}.zip"
    )


def train(args: argparse.Namespace) -> Path:
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but PyTorch cannot access a CUDA device")
    device = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    print(f"Training PPO on {device}")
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
        device=device,
    )
    progress_callback = TrainingProgressCallback(
        training_plot_title(args, device),
        update_interval=args.plot_update_steps,
        enabled=not args.no_plot,
    )
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=progress_callback,
    )
    training_env.close()

    save_path = args.save_controller or (
        ROOT
        / "outputs"
        / "controllers"
        / checkpoint_filename(
            args.case,
            args.total_timesteps,
            device=device,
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
    progress_callback.show_final()
    return save_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=MANEUVER_BENCHMARK_CASES, default="depth-only")
    parser.add_argument("--total-timesteps", type=int, default=10000)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="training device; auto selects CUDA when available",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-steps", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-episode-steps", type=int)
    parser.add_argument(
        "--plot-update-steps",
        type=int,
        default=250,
        help="minimum timesteps between live figure refreshes",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="disable the live training figure",
    )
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
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but PyTorch cannot access a CUDA device")
    if args.max_episode_steps is not None and args.max_episode_steps < 1:
        parser.error("--max-episode-steps must be positive")
    if args.plot_update_steps < 1:
        parser.error("--plot-update-steps must be positive")

    train(args)


if __name__ == "__main__":
    main()
