# -*- coding: utf-8 -*-
"""因子子包：NHC 因子（残差/解析雅可比）与自适应噪声模型。"""

from __future__ import annotations

from .adaptive_noise import (
    NhcNoiseConfig,
    adaptive_sigma,
    fixed_sigma,
    sigma_to_variance,
    zero_velocity_sigma,
)
from .nhc_factor import (
    SELECT_LAT_UP,
    NhcObservation,
    information_matrix,
    nhc_jacobians,
    nhc_residual,
    numeric_jacobians,
)

__all__ = [
    "NhcNoiseConfig",
    "NhcObservation",
    "SELECT_LAT_UP",
    "adaptive_sigma",
    "fixed_sigma",
    "information_matrix",
    "nhc_jacobians",
    "nhc_residual",
    "numeric_jacobians",
    "sigma_to_variance",
    "zero_velocity_sigma",
]
