from pathlib import Path

import numpy as np

from .DQL import (
    DQLController,
    DQNController,
    load_dqn_controller,
    save_dqn_controller,
)
from .tabular_rl import (
    DiscreteTabularRL,
    ExpectedSarsaController,
    QLearningController,
    SarsaController,
)
from .tabular_rl import (
    load_controller as load_tabular_controller,
)
from .tabular_rl import (
    save_controller as save_tabular_controller,
)


def save_controller(
    controller: DiscreteTabularRL | DQNController,
    path: str | Path,
) -> None:
    if isinstance(controller, DQNController):
        save_dqn_controller(controller, path)
    else:
        save_tabular_controller(controller, path)


def load_controller(path: str | Path) -> DiscreteTabularRL | DQNController:
    with np.load(path, allow_pickle=False) as checkpoint:
        if "algorithm" not in checkpoint.files:
            return load_tabular_controller(path)
        algorithm = str(checkpoint["algorithm"].item())
    if algorithm == DQNController.__name__:
        return load_dqn_controller(path)
    return load_tabular_controller(path)


__all__ = [
    "DQLController",
    "DQNController",
    "DiscreteTabularRL",
    "ExpectedSarsaController",
    "QLearningController",
    "SarsaController",
    "load_controller",
    "load_dqn_controller",
    "save_controller",
    "save_dqn_controller",
]
