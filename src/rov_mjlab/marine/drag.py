from __future__ import annotations

import numpy as np

from ..frames import quat_inverse_rotate, quat_rotate
from ..params import ROVCfg


def drag_wrench(
    cfg: ROVCfg,
    quaternion_wxyz: np.ndarray,
    linear_velocity_world: np.ndarray,
    angular_velocity_world: np.ndarray,
    current_world: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    current = np.asarray(cfg.current if current_world is None else current_world)
    v_body = quat_inverse_rotate(quaternion_wxyz, linear_velocity_world - current)
    w_body = quat_inverse_rotate(quaternion_wxyz, angular_velocity_world)
    d1v = np.asarray(cfg.drag_linear_v)
    d2v = np.asarray(cfg.drag_quadratic_v)
    d1w = np.asarray(cfg.drag_linear_w)
    d2w = np.asarray(cfg.drag_quadratic_w)
    force_body = -d1v * v_body - d2v * np.abs(v_body) * v_body
    torque_body = -d1w * w_body - d2w * np.abs(w_body) * w_body
    return quat_rotate(quaternion_wxyz, force_body), quat_rotate(quaternion_wxyz, torque_body)
