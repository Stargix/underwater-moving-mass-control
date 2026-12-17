"""Train Q-learning or DQN on randomized MuJoCo benchmark trajectories.

Run from the repository root:
    uv run python src/rov_gym_env/train_benchmark_rl.py --episodes 20
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rov_gym_env import DQNController, QLearningController, ROVTrajectoryEnv, save_controller
from rov_gym_env.training_progress import TrainingProgressPlot
from rov_mjlab.params import load_config
from rov_mjlab.references import (
    MANEUVER_BENCHMARK_CASES,
    ArcDescentManeuver,
    ManeuverBenchmark,
    RetimedManeuver,
    make_maneuver_benchmark,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "thibault_rov_provisional.yaml"
Transition = tuple[np.ndarray, np.ndarray, float, np.ndarray, bool, bool]


def randomized_reference(
    case: str,
    start_position: tuple[float, float, float],
    rng: np.random.Generator,
    variation: float,
) -> RetimedManeuver:
    """Sample a registered path with bounded speed and maneuver variations."""
    if not np.isfinite(variation) or not 0.0 <= variation < 1.0:
        raise ValueError("variation must be in [0, 1)")

    reference = make_maneuver_benchmark(case, start_position)

    def scale(value: float) -> float:
        return value * float(rng.uniform(1.0 - variation, 1.0 + variation))

    changes = {}
    if isinstance(reference, ManeuverBenchmark) and reference.turn_angle_rad != 0:
        direction = np.sign(reference.turn_angle_rad)
        if variation > 0 and rng.integers(2):
            direction *= -1
        changes["turn_angle_rad"] = float(
            direction * scale(abs(reference.turn_angle_rad))
        )
    if getattr(reference, "depth_distance_m", 0.0) > 0:
        changes["depth_distance_m"] = scale(reference.depth_distance_m)
    if isinstance(reference, ArcDescentManeuver):
        minimum_radius = (
            reference.ramp_s * reference.forward_speed_m_s / (2.0 * np.pi) * 1.01
        )
        changes["radius_m"] = max(scale(reference.radius_m), minimum_radius)
    if changes:
        reference = replace(reference, **changes)

    return RetimedManeuver(
        reference,
        forward_speed_m_s=scale(reference.forward_speed_m_s),
    )


def checkpoint_filename(
    cases: list[str],
    episodes: int,
    action_granularity: int,
    *,
    algorithm: str = "q-learning",
    variation: float,
    batch_size: int,
    replay_capacity: int,
    seed: int,
    alpha: float,
    gamma: float,
    epsilon: float,
    epsilon_decay: float,
    epsilon_min: float,
    learning_rate: float = 1e-3,
    hidden_size: int = 128,
    target_update_interval: int = 250,
) -> str:
    if tuple(cases) == MANEUVER_BENCHMARK_CASES:
        case_label = "all-benchmarks"
    elif len(cases) == 1:
        case_label = cases[0]
    elif len(cases) <= 3:
        case_label = "+".join(cases)
    else:
        case_label = f"mix{len(cases)}"
    filename = (
        f"{algorithm}_{case_label}_ep{episodes}_granularity{action_granularity}"
        f"_variation{variation:g}_batch{batch_size}_replay{replay_capacity}"
        f"_seed{seed}"
    )
    if algorithm == "dqn":
        filename += (
            f"_lr{learning_rate:g}_hidden{hidden_size}"
            f"_target{target_update_interval}_gamma{gamma:g}"
            f"_epsilon{epsilon:g}_decay{epsilon_decay:g}_min{epsilon_min:g}"
        )
    else:
        filename += (
            f"_alpha{alpha:g}_gamma{gamma:g}_epsilon{epsilon:g}"
            f"_decay{epsilon_decay:g}_min{epsilon_min:g}"
        )
    return f"{filename}.npz"


def train(args: argparse.Namespace) -> Path:
    rng = np.random.default_rng(args.seed)
    config = load_config(args.config)
    algorithm = getattr(args, "algorithm", "q-learning")
    if algorithm == "dqn":
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        controller = DQNController(
            gamma=args.gamma,
            epsilon=args.epsilon,
            epsilon_decay=args.epsilon_decay,
            epsilon_min=args.epsilon_min,
            action_granularity=args.action_granularity,
            learning_rate=args.learning_rate,
            hidden_size=args.hidden_size,
            replay_capacity=args.replay_capacity,
            batch_size=args.batch_size,
            target_update_interval=args.target_update_interval,
        )
        print(f"Training DQN on {controller.device}")
    else:
        controller = QLearningController(
            alpha=args.alpha,
            gamma=args.gamma,
            epsilon=args.epsilon,
            epsilon_decay=args.epsilon_decay,
            epsilon_min=args.epsilon_min,
            action_granularity=args.action_granularity,
        )
    controller.rng = np.random.default_rng(args.seed)
    if algorithm == "dqn":
        algorithm_parameters = (
            f"lr={args.learning_rate:g}, hidden={args.hidden_size}, "
            f"target={args.target_update_interval}, gamma={args.gamma:g}, "
            f"epsilon={args.epsilon:g}/{args.epsilon_decay:g}/{args.epsilon_min:g}, "
            f"device={controller.device}"
        )
    else:
        algorithm_parameters = (
            f"alpha={args.alpha:g}, gamma={args.gamma:g}, "
            f"epsilon={args.epsilon:g}/{args.epsilon_decay:g}/{args.epsilon_min:g}"
        )
    cases_title = ",".join(args.cases) if len(args.cases) <= 3 else f"{len(args.cases)} cases"
    progress_plot = TrainingProgressPlot(
        f"{algorithm.upper()} training | cases={cases_title} | episodes={args.episodes} "
        f"| granularity={args.action_granularity} | variation={args.variation:g} "
        f"| batch={args.batch_size} | replay={args.replay_capacity} | seed={args.seed} "
        f"| {algorithm_parameters}",
        update_interval=getattr(args, "plot_update_steps", 250),
        enabled=not getattr(args, "no_plot", True),
    )
    progress_plot.start()
    replay: list[Transition] = []
    replay_cursor = 0
    total_training_steps = 0
    last_plot_step = 0

    for episode in range(args.episodes):
        case = args.cases[int(rng.integers(len(args.cases)))]
        reference = randomized_reference(
            case,
            config.initial_position,
            rng,
            args.variation,
        )
        env = ROVTrajectoryEnv(
            reference=reference,
            config_path=args.config,
            max_episode_steps=args.max_episode_steps,
        )
        observation, _ = env.reset(seed=args.seed + episode)
        total_reward = 0.0
        transitions = 0

        while True:
            action = controller.act(observation, explore=True)
            next_observation, reward, terminated, truncated, info = env.step(action)
            transition = (
                observation.copy(),
                action.copy(),
                float(reward),
                next_observation.copy(),
                terminated,
                truncated,
            )
            if algorithm == "dqn":
                controller.update(*transition)
            else:
                if len(replay) < args.replay_capacity:
                    replay.append(transition)
                else:
                    replay[replay_cursor] = transition
                replay_cursor = (replay_cursor + 1) % args.replay_capacity
                if len(replay) >= args.batch_size:
                    indices = rng.choice(len(replay), size=args.batch_size, replace=False)
                    for index in indices:
                        controller.update(*replay[int(index)])

            total_reward += reward
            transitions += 1
            total_training_steps += 1
            observation = next_observation
            if (
                total_training_steps - last_plot_step
                >= getattr(args, "plot_update_steps", 250)
            ):
                progress_plot.refresh(
                    f"episode {episode + 1}/{args.episodes}, "
                    f"step {transitions}, total steps {total_training_steps:,}"
                )
                last_plot_step = total_training_steps
            if terminated or truncated:
                break

        env.close()
        progress_plot.add_episode(total_reward, transitions)
        progress_plot.refresh(
            f"episode {episode + 1}/{args.episodes}, "
            f"total steps {total_training_steps:,}",
            force=True,
        )
        last_plot_step = total_training_steps
        controller.decay_epsilon()
        replay_size = (
            len(controller.replay_buffer)
            if algorithm == "dqn"
            else len(replay)
        )
        print(
            f"Episode {episode + 1:3d}/{args.episodes}: "
            f"case={case}, steps={transitions}, reward={total_reward:.2f}, "
            f"final_error={info['distance_to_trajectory']:.3f} m, "
            f"replay={replay_size}"
        )

    save_path = args.save_controller or (
        ROOT
        / "outputs"
        / "controllers"
        / checkpoint_filename(
            args.cases,
            args.episodes,
            args.action_granularity,
            algorithm=algorithm,
            variation=args.variation,
            batch_size=args.batch_size,
            replay_capacity=args.replay_capacity,
            seed=args.seed,
            alpha=args.alpha,
            gamma=args.gamma,
            epsilon=args.epsilon,
            epsilon_decay=args.epsilon_decay,
            epsilon_min=args.epsilon_min,
            learning_rate=getattr(args, "learning_rate", 1e-3),
            hidden_size=getattr(args, "hidden_size", 128),
            target_update_interval=getattr(args, "target_update_interval", 250),
        )
    )
    save_controller(controller, save_path)
    print(f"Saved controller: {save_path}")
    progress_plot.show_final()
    return save_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=("q-learning", "dqn"), default="q-learning")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=MANEUVER_BENCHMARK_CASES,
        default=list(MANEUVER_BENCHMARK_CASES),
        help="benchmark cases to sample; defaults to all registered cases",
    )
    parser.add_argument("--variation", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.3,
        help="tabular Q-learning rate (ignored by DQN)",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--target-update-interval", type=int, default=250)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--epsilon", type=float, default=0.25)
    parser.add_argument("--epsilon-decay", type=float, default=0.98)
    parser.add_argument("--epsilon-min", type=float, default=0.02)
    parser.add_argument("--action-granularity", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--replay-capacity", type=int, default=10000)
    parser.add_argument("--max-episode-steps", type=int)
    parser.add_argument("--plot-update-steps", type=int, default=250)
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="disable the live training figure",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--save-controller", type=Path)
    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if args.action_granularity < 2:
        parser.error("--action-granularity must be at least 2")
    if args.batch_size < 1 or args.replay_capacity < args.batch_size:
        parser.error("--replay-capacity must be at least --batch-size, both positive")
    if args.max_episode_steps is not None and args.max_episode_steps < 1:
        parser.error("--max-episode-steps must be positive")
    if args.plot_update_steps < 1:
        parser.error("--plot-update-steps must be positive")
    if not 0.0 <= args.variation < 1.0:
        parser.error("--variation must be in [0, 1)")

    train(args)


if __name__ == "__main__":
    main()
