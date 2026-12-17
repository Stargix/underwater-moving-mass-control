"""Interactive episode-reward and episode-length plots for RL training."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np


class TrainingProgressPlot:
    """Keep a live figure of completed episode rewards and lengths."""

    def __init__(
        self,
        title: str,
        *,
        update_interval: int = 250,
        enabled: bool = True,
    ):
        if update_interval < 1:
            raise ValueError("update_interval must be positive")
        self.title = title
        self.update_interval = update_interval
        self.enabled = enabled
        self.episode_rewards: list[float] = []
        self.episode_lengths: list[int] = []
        self._last_update = 0
        self.figure = None
        self.reward_axis = None
        self.length_axis = None

    def start(self) -> None:
        if not self.enabled:
            return
        backend = matplotlib.get_backend().lower()
        if backend in {"agg", "cairo", "pdf", "pgf", "ps", "svg", "template"} or (
            "inline" in backend
        ):
            print(
                f"Live training figure unavailable with Matplotlib backend "
                f"{matplotlib.get_backend()!r}; use a GUI backend or disable plotting."
            )
            self.enabled = False
            return

        plt.ion()
        self.figure, (self.reward_axis, self.length_axis) = plt.subplots(
            2,
            1,
            figsize=(10, 7),
            sharex=True,
        )
        self.figure.suptitle(self.title)
        self.reward_axis.set_ylabel("Reward")
        self.length_axis.set_xlabel("Episode")
        self.length_axis.set_ylabel("Steps")
        for axis in (self.reward_axis, self.length_axis):
            axis.grid(True)
        self.figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
        plt.show(block=False)

    def add_episode(self, reward: float, length: int) -> None:
        self.episode_rewards.append(float(reward))
        self.episode_lengths.append(int(length))

    def refresh(self, progress: str, *, force: bool = False) -> None:
        if not self.enabled or self.figure is None:
            return
        latest_count = len(self.episode_rewards)
        if not force and latest_count == self._last_update:
            self.figure.suptitle(f"{self.title}\n{progress}")
            self.figure.canvas.draw_idle()
            self.figure.canvas.flush_events()
            plt.pause(0.001)
            return

        episodes = np.arange(1, latest_count + 1)
        self.reward_axis.clear()
        if latest_count:
            self.reward_axis.plot(
                episodes,
                self.episode_rewards,
                alpha=0.45,
                label="Episode reward",
            )
            window = min(10, latest_count)
            if window > 1:
                smoothed = np.convolve(
                    self.episode_rewards,
                    np.ones(window) / window,
                    mode="valid",
                )
                self.reward_axis.plot(
                    episodes[window - 1 :],
                    smoothed,
                    label=f"{window}-episode mean",
                )
                self.reward_axis.legend()

        self.reward_axis.set_ylabel("Reward")
        self.reward_axis.grid(True)
        self.length_axis.clear()
        if latest_count:
            self.length_axis.plot(
                episodes,
                self.episode_lengths,
                color="tab:green",
            )
        self.length_axis.set_xlabel("Episode")
        self.length_axis.set_ylabel("Steps")
        self.length_axis.grid(True)
        self.figure.suptitle(f"{self.title}\n{progress}")
        self.figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
        self.figure.canvas.draw_idle()
        self.figure.canvas.flush_events()
        plt.pause(0.001)
        self._last_update = latest_count

    def show_final(self) -> None:
        if self.enabled and self.figure is not None:
            plt.ioff()
            plt.show(block=True)
