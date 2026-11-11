from __future__ import annotations

import numpy as np


def quat_rotate(q_wxyz: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Rotate a vector body->world with MuJoCo's wxyz quaternion convention."""
    qv = q_wxyz[1:]
    return vector + 2.0 * np.cross(qv, np.cross(qv, vector) + q_wxyz[0] * vector)


def quat_inverse_rotate(q_wxyz: np.ndarray, vector: np.ndarray) -> np.ndarray:
    q_inv = q_wxyz.copy()
    q_inv[1:] *= -1
    return quat_rotate(q_inv, vector)


def yaw_quaternion(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], dtype=np.float64)


def quaternion_angle_error(a: np.ndarray, b: np.ndarray) -> float:
    dot = float(np.clip(abs(np.dot(a, b)), 0.0, 1.0))
    return 2.0 * np.arccos(dot)
