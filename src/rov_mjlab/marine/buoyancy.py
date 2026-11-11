from __future__ import annotations

import numpy as np

from ..frames import quat_rotate
from ..params import ROVCfg


def buoyancy_wrench(cfg: ROVCfg, quaternion_wxyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    force = np.array([0.0, 0.0, cfg.water_density * cfg.volume * cfg.gravity])
    torque = np.cross(quat_rotate(quaternion_wxyz, np.asarray(cfg.buoyancy_center)), force)
    return force, torque
