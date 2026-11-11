"""Fossen hydrodynamics and its generalized-coordinate adapter for MuJoCo.

The Coriolis implementation is called directly from pinned upstream PVS code.
All forces here are at the hull origin; velocity order is [linear, angular].
"""

from __future__ import annotations

import numpy as np

from .._vendor.fossen_gnc import m2c
from ..params import ROVCfg


def added_mass_bias(cfg: ROVCfg, nu_relative: np.ndarray) -> np.ndarray:
    ma = np.diag(cfg.added_mass)
    # Free-joint translation is world velocity. Body-relative derivative is
    # R.T*a_world - omega x v_relative for a constant world-frame current.
    convective = np.r_[np.cross(nu_relative[3:], nu_relative[:3]), np.zeros(3)]
    return ma @ convective - m2c(ma, nu_relative) @ nu_relative


def generalized_added_mass(cfg: ROVCfg, jacobian_body: np.ndarray) -> np.ndarray:
    return jacobian_body.T @ np.diag(cfg.added_mass) @ jacobian_body
