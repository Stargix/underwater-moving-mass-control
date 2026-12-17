"""Train and test a Gym RL controller with the ROV environment.

Run from the repository root:
    uv run python src/rov_gym_env/test_gym_env.py
    uv run python src/rov_gym_env/test_gym_env.py --algorithm sarsa
    uv run python src/rov_gym_env/test_gym_env.py --algorithm dqn
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rov_gym_env import ROVTrajectoryEnv
from rov_gym_env.controllers import (
    DQNController,
    ExpectedSarsaController,
    QLearningController,
    SarsaController,
    load_controller,
    save_controller,
)

ROOT = Path(__file__).resolve().parents[2]


def make_controller(
    name,
    action_granularity,
    *,
    alpha=0.3,
    gamma=0.95,
    epsilon=0.25,
    epsilon_decay=0.98,
    epsilon_min=0.02,
    learning_rate=1e-3,
    hidden_size=128,
):
    if name == "dqn":
        return DQNController(
            gamma=gamma,
            epsilon=epsilon,
            epsilon_decay=epsilon_decay,
            epsilon_min=epsilon_min,
            action_granularity=action_granularity,
            learning_rate=learning_rate,
            hidden_size=hidden_size,
        )
    controllers = {
        "q-learning": QLearningController,
        "sarsa": SarsaController,
        "expected-sarsa": ExpectedSarsaController,
    }
    if name not in controllers:
        raise ValueError(f"Unknown algorithm: {name}")
    return controllers[name](
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        epsilon_min=epsilon_min,
        action_granularity=action_granularity,
    )


def checkpoint_filename(
    algorithm: str,
    episodes: int,
    action_granularity: int,
    *,
    alpha: float,
    gamma: float,
    epsilon: float,
    epsilon_decay: float,
    epsilon_min: float,
    learning_rate: float = 1e-3,
    hidden_size: int = 128,
) -> str:
    """Build a readable checkpoint name from the training configuration."""
    if algorithm == "dqn":
        return (
            f"dqn_ep{episodes}_granularity{action_granularity}"
            f"_hidden{hidden_size}_lr{learning_rate:g}"
            f"_gamma{gamma:g}_epsilon{epsilon:g}"
            f"_decay{epsilon_decay:g}_min{epsilon_min:g}"
            "_batch32_replay10000_target250.npz"
        )
    return (
        f"{algorithm}_ep{episodes}_granularity{action_granularity}"
        f"_alpha{alpha:g}_gamma{gamma:g}_epsilon{epsilon:g}"
        f"_decay{epsilon_decay:g}_min{epsilon_min:g}.npz"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--algorithm",
        choices=("q-learning", "sarsa", "expected-sarsa", "dqn"),
        default="q-learning",
    )
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=0.3, help="Q-learning rate")
    parser.add_argument("--gamma", type=float, default=0.95, help="discount factor")
    parser.add_argument("--epsilon", type=float, default=0.25, help="initial exploration rate")
    parser.add_argument("--epsilon-decay", type=float, default=0.98)
    parser.add_argument("--epsilon-min", type=float, default=0.02)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument(
        "--load-controller",
        type=Path,
        help="evaluate a saved controller instead of training a new one",
    )
    parser.add_argument(
        "--save-controller",
        type=Path,
        help="checkpoint path (default filename includes training parameters)",
    )
    parser.add_argument(
        "--action-granularity",
        type=int,
        default=3,
        help="number of discrete values per action dimension (-1 to 1)",
    )
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if args.action_granularity < 2:
        parser.error("--action-granularity must be at least 2")

    trajectory = np.array(
        [
            [0.0, 0.0, 0.0, -3.0],
            [4.0, 1.0, 0.0, -3.0],
        ],
        dtype=np.float64,
    )
    env = ROVTrajectoryEnv(
        trajectory,
        max_episode_steps=200,
        success_radius=0.15,
    )
    controller = (
        load_controller(args.load_controller)
        if args.load_controller
        else make_controller(
            args.algorithm,
            args.action_granularity,
            alpha=args.alpha,
            gamma=args.gamma,
            epsilon=args.epsilon,
            epsilon_decay=args.epsilon_decay,
            epsilon_min=args.epsilon_min,
            learning_rate=args.learning_rate,
            hidden_size=args.hidden_size,
        )
    )
    if args.load_controller:
        print(f"Loaded controller: {type(controller).__name__} ({args.load_controller})")
    else:
        for episode in range(args.episodes):
            observation, _ = env.reset(seed=episode)
            total_reward = 0.0

            while True:
                action = controller.act(observation, explore=True)
                next_observation, reward, terminated, truncated, next_info = env.step(action)
                controller.update(
                    observation,
                    action,
                    reward,
                    next_observation,
                    terminated,
                    truncated,
                )
                total_reward += reward
                observation = next_observation
                if terminated or truncated:
                    break

            controller.decay_epsilon()
            print(
                f"Episode {episode + 1:3d}: "
                f"reward={total_reward:8.2f}, "
                f"final_error={next_info['distance_to_trajectory']:.3f} m"
            )

        save_path = args.save_controller or (
            ROOT
            / "outputs"
            / "controllers"
            / checkpoint_filename(
                args.algorithm,
                args.episodes,
                args.action_granularity,
                alpha=args.alpha,
                gamma=args.gamma,
                epsilon=args.epsilon,
                epsilon_decay=args.epsilon_decay,
                epsilon_min=args.epsilon_min,
                learning_rate=args.learning_rate,
                hidden_size=args.hidden_size,
            )
        )
        save_controller(controller, save_path)
        print(f"Saved controller: {save_path}")

    print("\nTesting greedy policy...")
    observation, info = env.reset(seed=args.episodes)
    total_reward = 0.0
    while True:
        action = controller.greedy_action(observation)
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break

    print(
        f"Algorithm: {type(controller).__name__}, "
        f"test reward={total_reward:.2f}, "
        f"final_error={info['distance_to_trajectory']:.3f} m"
    )
    env.close()


if __name__ == "__main__":
    main()
