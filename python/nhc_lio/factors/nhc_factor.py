# -*- coding: utf-8 -*-
"""NHC 因子：残差、解析雅可比与观测结构（论文式 13~15 的工程实现）。

数学定义（论文 II-C-2）：

    r_v = (1/t_ij) · [ R_iᵀ (p_j − p_i) ]_{lat, up} − v^{net}_{lat, up}

- 残差维度 2（载体系 y 左 = 横向，z 上 = 垂向）；
- 时间项 ``tau = t_ij`` 为相邻关键帧时间差（s）；
- 观测 ``v_lat, v_up`` 来自 NHC-Net（m/s）。

扰动约定（本工程自研求解器与 C++ 因子共同遵守）：
    ``T(ξ) = T ∘ Exp(ξ)``，``ξ = [θ(3), ρ(3)]``，即**右扰动**（体坐标系），
    平移更新为 ``p ← p + R·V(θ)·ρ``。在 ``θ→0`` 时即为 ``p ← p + R ρ``。
    注意：GTSAM ``Pose3::Retract`` 的局部坐标约定需在接入时另行核对（见差异追踪表 T-02/T-06）。

解析雅可比（2×6 每块）：

    ∂r/∂θ_i = (1/τ) · S · [u]_× ,   u = R_iᵀ (p_j − p_i)
    ∂r/∂ρ_i = −(1/τ) · S
    ∂r/∂θ_j = 0
    ∂r/∂ρ_j = (1/τ) · S · R_iᵀ R_j

其中 ``S = [[0,1,0],[0,0,1]]`` 为横向/垂向选择矩阵。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry.se3 import Pose, hat

#: 横向（y）与垂向（z）选择矩阵
SELECT_LAT_UP = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class NhcObservation:
    """NHC 伪观测（由 NHC-Net / 真值 / 零速度假设提供）。"""

    time: float
    v_lat: float
    v_up: float
    sigma_lat: float
    sigma_up: float
    confidence: float
    source: str          # net / oracle / zero

    def __post_init__(self) -> None:
        if not np.isfinite(self.time):
            raise ValueError(f"NHC 观测时间戳必须有限：{self.time}")
        if not (np.isfinite(self.v_lat) and np.isfinite(self.v_up)):
            raise ValueError("NHC 观测速度必须有限")
        if not (np.isfinite(self.sigma_lat) and np.isfinite(self.sigma_up)):
            raise ValueError(
                f"NHC 噪声标准差必须有限：σ_lat={self.sigma_lat}, σ_up={self.sigma_up}"
            )
        if self.sigma_lat <= 0.0 or self.sigma_up <= 0.0:
            raise ValueError(f"NHC 噪声必须为正：σ_lat={self.sigma_lat}, σ_up={self.sigma_up}")
        if not np.isfinite(self.confidence) or not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"置信度必须为有限值且位于 [0,1]：{self.confidence}")


def nhc_residual(
    pose_i: Pose,
    pose_j: Pose,
    tau: float,
    observation: NhcObservation,
) -> np.ndarray:
    """计算 2 维 NHC 残差。"""
    if not np.isfinite(tau) or tau <= 0.0:
        raise ValueError(f"时间间隔必须为有限正数：{tau}")
    d = pose_j.pos - pose_i.pos
    u = pose_i.rot.T @ d
    predicted = SELECT_LAT_UP @ u / tau
    measured = np.array([observation.v_lat, observation.v_up], dtype=float)
    return predicted - measured


def nhc_jacobians(
    pose_i: Pose,
    pose_j: Pose,
    tau: float,
) -> tuple[np.ndarray, np.ndarray]:
    """返回 ``(J_i, J_j)``，形状均为 (2, 6)，列顺序 ``[θ(3), ρ(3)]``。"""
    if not np.isfinite(tau) or tau <= 0.0:
        raise ValueError(f"时间间隔必须为有限正数：{tau}")
    d = pose_j.pos - pose_i.pos
    u = pose_i.rot.T @ d

    jac_i = np.zeros((2, 6))
    jac_i[:, 0:3] = (SELECT_LAT_UP @ hat(u)) / tau
    jac_i[:, 3:6] = -SELECT_LAT_UP / tau

    jac_j = np.zeros((2, 6))
    jac_j[:, 3:6] = (SELECT_LAT_UP @ (pose_i.rot.T @ pose_j.rot)) / tau
    return jac_i, jac_j


def numeric_jacobians(
    pose_i: Pose,
    pose_j: Pose,
    tau: float,
    observation: NhcObservation,
    epsilon: float,
) -> tuple[np.ndarray, np.ndarray]:
    """中心差分数值雅可比（用于与解析雅可比对照）。"""
    from ..geometry.se3 import retract

    jac_i = np.zeros((2, 6))
    jac_j = np.zeros((2, 6))
    for k in range(6):
        delta = np.zeros(6)
        delta[k] = epsilon
        plus = nhc_residual(retract(pose_i, delta), pose_j, tau, observation)
        minus = nhc_residual(retract(pose_i, -delta), pose_j, tau, observation)
        jac_i[:, k] = (plus - minus) / (2.0 * epsilon)
    for k in range(6):
        delta = np.zeros(6)
        delta[k] = epsilon
        plus = nhc_residual(pose_i, retract(pose_j, delta), tau, observation)
        minus = nhc_residual(pose_i, retract(pose_j, -delta), tau, observation)
        jac_j[:, k] = (plus - minus) / (2.0 * epsilon)
    return jac_i, jac_j


def information_matrix(observation: NhcObservation) -> np.ndarray:
    """2×2 信息矩阵（对角，σ 为有限正标准差，严格正定）。"""
    w_lat = 1.0 / (float(observation.sigma_lat) ** 2)
    w_up = 1.0 / (float(observation.sigma_up) ** 2)
    if not (np.isfinite(w_lat) and np.isfinite(w_up) and w_lat > 0.0 and w_up > 0.0):
        raise ValueError(f"信息矩阵退化或非有限：w=({w_lat}, {w_up})")
    return np.diag([w_lat, w_up])
