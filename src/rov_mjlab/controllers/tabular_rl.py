"""Adapter for running a saved discrete Gym RL policy in benchmark trials."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from ..params import ROVCfg
from ..references import ReferenceTrajectory
from ..scenarios import Command


@runtime_checkable
class GreedyPolicy(Protocol):
    action_granularity: int

    def greedy_action(self, observation: np.ndarray) -> np.ndarray: ...


@runtime_checkable
class ContinuousPolicy(Protocol):
    def predict(
        self,
        observation: np.ndarray,
        *,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, object | None]: ...


class TabularRLController:
    """Use a discrete or continuous Gym policy in benchmark trials."""

    def __init__(
        self,
        policy: GreedyPolicy | ContinuousPolicy,
        vehicle: ROVCfg,
        checkpoint: str | Path,
    ):
        if len(vehicle.thrusters) != 2 or vehicle.moving_mass <= 0:
            raise ValueError(
                "The Gym RL controller requires two thrusters and a moving mass"
            )
        if not isinstance(policy, (GreedyPolicy, ContinuousPolicy)):
            raise TypeError("policy must provide greedy_action() or predict()")
        self.policy = policy
        self.vehicle = vehicle
        self.parameters = {
            "algorithm": type(policy).__name__,
            "checkpoint": str(Path(checkpoint).resolve()),
        }
        if isinstance(policy, GreedyPolicy):
            self.parameters["action_granularity"] = policy.action_granularity
        self.previous_action = np.zeros(3, dtype=np.float32)

    def __call__(
        self, observation: dict, reference: ReferenceTrajectory
    ) -> Command:
        time_s = self._scalar(observation, "time_s")
        position = self._vector(observation, "position_world_m", 3)
        velocity = self._vector(
            observation, "linear_velocity_world_m_s", 3, missing_as_zero=True
        )
        quaternion = self._vector(observation, "quaternion_wxyz", 4)
        angular_velocity = self._vector(observation, "angular_velocity_body_rad_s", 3)
        rail_position = self._scalar(observation, "rail_position_m")
        rail_velocity = self._scalar(
            observation, "rail_velocity_m_s", missing_as_zero=True
        )
        target_position, target_velocity = reference.sample(time_s)
        policy_observation = np.concatenate(
            (
                position,
                velocity,
                quaternion,
                angular_velocity,
                [rail_position, rail_velocity],
                target_position,
                target_velocity,
                self.previous_action,
            )
        ).astype(np.float32)

        if isinstance(self.policy, GreedyPolicy):
            policy_action = self.policy.greedy_action(policy_observation)
        else:
            policy_action, _ = self.policy.predict(
                policy_observation,
                deterministic=True,
            )
        action = np.asarray(policy_action, dtype=float)
        if (
            action.shape != (3,)
            or not np.isfinite(action).all()
            or np.any(action < -1.0)
            or np.any(action > 1.0)
        ):
            raise ValueError("Tabular RL policy must return a finite action in [-1, 1]^3")
        self.previous_action = action.astype(np.float32)
        low, high = self.vehicle.rail_range
        rail_target = low + (float(action[2]) + 1.0) * 0.5 * (high - low)
        return Command(
            left=float(action[0]),
            right=float(action[1]),
            rail_position=float(rail_target),
        )

    @staticmethod
    def _vector(
        observation: dict,
        name: str,
        size: int,
        *,
        missing_as_zero: bool = False,
    ) -> np.ndarray:
        value = observation.get(name)
        if value is None:
            if missing_as_zero:
                return np.zeros(size, dtype=float)
            raise ValueError(f"Required measurement {name!r} is unavailable")
        vector = np.asarray(value, dtype=float)
        if vector.shape != (size,) or not np.isfinite(vector).all():
            raise ValueError(f"Measurement {name!r} must be a finite {size}-vector")
        return vector

    @staticmethod
    def _scalar(
        observation: dict, name: str, *, missing_as_zero: bool = False
    ) -> float:
        value = observation.get(name)
        if value is None:
            if missing_as_zero:
                return 0.0
            raise ValueError(f"Required measurement {name!r} is unavailable")
        scalar = float(value)
        if not np.isfinite(scalar):
            raise ValueError(f"Measurement {name!r} must be finite")
        return scalar
