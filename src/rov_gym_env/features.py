"""Shared tracking features used by the Gym reward and tabular state."""

import numpy as np
from scipy.spatial.transform import Rotation

OBSERVATION_SIZE = 24


def tracking_errors(observation: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return position error in metres and normalized speed/heading errors."""
    observation = np.asarray(observation, dtype=np.float64)
    if observation.shape != (OBSERVATION_SIZE,) or not np.isfinite(observation).all():
        raise ValueError(f"observation must be a finite {OBSERVATION_SIZE}-vector")

    position_error = observation[15:18] - observation[0:3]
    velocity = observation[3:6]
    target_velocity = observation[18:21]
    target_speed = float(np.linalg.norm(target_velocity))
    along_track_speed = (
        float(np.dot(velocity, target_velocity / target_speed))
        if target_speed > 1e-6
        else float(np.linalg.norm(velocity))
    )
    speed_error = (along_track_speed - target_speed) / 0.05

    if float(np.linalg.norm(target_velocity[:2])) > 0.005:
        quaternion = observation[6:10]
        yaw = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_euler("xyz")[2]
        target_heading = np.arctan2(target_velocity[1], target_velocity[0])
        heading_error = np.arctan2(
            np.sin(yaw - target_heading),
            np.cos(yaw - target_heading),
        )
        normalized_heading_error = heading_error / np.deg2rad(15.0)
    else:
        normalized_heading_error = 0.0

    return position_error, float(speed_error), float(normalized_heading_error)
