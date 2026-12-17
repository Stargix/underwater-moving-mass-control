import argparse

from rov_gym_env.train_ppo import training_plot_title


def test_ppo_training_plot_title_includes_algorithm_and_run_parameters():
    args = argparse.Namespace(
        case="depth-only",
        total_timesteps=12000,
        learning_rate=0.0003,
        gamma=0.99,
        seed=7,
        n_steps=512,
        batch_size=64,
    )

    title = training_plot_title(args, "cuda")

    assert title == (
        "PPO training | case=depth-only | timesteps=12000 | lr=0.0003 "
        "| gamma=0.99 | seed=7 | n_steps=512 | batch_size=64 | device=cuda"
    )
