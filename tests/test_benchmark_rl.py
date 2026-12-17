import argparse

import numpy as np

from rov_gym_env import load_controller
from rov_gym_env.train_benchmark_rl import (
    DEFAULT_CONFIG,
    checkpoint_filename,
    randomized_reference,
    train,
)
from rov_mjlab.references import MANEUVER_BENCHMARK_CASES, RetimedManeuver


def test_randomized_reference_samples_all_registered_cases():
    rng = np.random.default_rng(42)
    start = (0.0, 0.0, -3.0)

    for case in MANEUVER_BENCHMARK_CASES:
        reference = randomized_reference(case, start, rng, variation=0.99)
        position, velocity = reference.sample(0.0)

        assert isinstance(reference, RetimedManeuver)
        assert reference.duration_s > 0
        np.testing.assert_allclose(position, start)
        assert np.isfinite(velocity).all()


def test_benchmark_training_collects_replay_and_saves_checkpoint(tmp_path):
    checkpoint = tmp_path / "benchmark-controller.npz"
    args = argparse.Namespace(
        seed=3,
        config=DEFAULT_CONFIG,
        alpha=0.3,
        gamma=0.95,
        epsilon=0.25,
        epsilon_decay=0.98,
        epsilon_min=0.02,
        action_granularity=2,
        replay_capacity=2,
        cases=["turn-only"],
        variation=0.1,
        batch_size=1,
        max_episode_steps=1,
        episodes=1,
        save_controller=checkpoint,
    )

    train(args)

    controller = load_controller(checkpoint)
    assert len(controller.q) == 1
    assert controller.action_granularity == 2


def test_dqn_benchmark_training_uses_internal_replay(tmp_path):
    checkpoint = tmp_path / "benchmark-dqn.npz"
    args = argparse.Namespace(
        algorithm="dqn",
        seed=3,
        config=DEFAULT_CONFIG,
        alpha=0.3,
        gamma=0.95,
        epsilon=0.25,
        epsilon_decay=0.98,
        epsilon_min=0.02,
        learning_rate=1e-3,
        hidden_size=8,
        target_update_interval=1,
        action_granularity=2,
        replay_capacity=2,
        cases=["turn-only"],
        variation=0.1,
        batch_size=1,
        max_episode_steps=1,
        episodes=1,
        save_controller=checkpoint,
    )

    train(args)

    controller = load_controller(checkpoint)
    assert controller.__class__.__name__ == "DQNController"
    assert controller.training_steps == 1


def test_benchmark_checkpoint_filename_identifies_case_mix_and_replay():
    filename = checkpoint_filename(
        ["turn-only", "helix"],
        12,
        3,
        variation=0.2,
        batch_size=16,
        replay_capacity=5000,
        seed=9,
        alpha=0.3,
        gamma=0.95,
        epsilon=0.25,
        epsilon_decay=0.98,
        epsilon_min=0.02,
    )

    assert filename.startswith(
        "q-learning_turn-only+helix_ep12_granularity3_variation0.2_batch16_replay5000_seed9"
    )


def test_dqn_checkpoint_filename_identifies_network_configuration():
    filename = checkpoint_filename(
        ["turn-only"],
        12,
        3,
        algorithm="dqn",
        variation=0.2,
        batch_size=16,
        replay_capacity=5000,
        seed=9,
        alpha=0.3,
        gamma=0.95,
        epsilon=0.25,
        epsilon_decay=0.98,
        epsilon_min=0.02,
        learning_rate=0.001,
        hidden_size=64,
        target_update_interval=100,
    )

    assert filename.startswith(
        "dqn_turn-only_ep12_granularity3_variation0.2_batch16_replay5000_seed9"
        "_lr0.001_hidden64_target100"
    )
