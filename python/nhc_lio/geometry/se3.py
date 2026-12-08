# -*- coding: utf-8 -*-
"""SE(3)/SO(3) 几何工具（纯 NumPy，无第三方优化库依赖）。

用途：
    NHC 因子残差、雅可比校验、仿真真值变换、轨迹评估都依赖同一套几何约定，
    因此集中在本模块，避免各处手写旋转矩阵导致约定漂移。

约定（与 GTSAM、论文保持一致）：
    - 位姿 ``T = (R, p)`` 表示「载体系 B → 世界系 W」，即 ``p_W = R * p_B + p``；
    - 旋转扰动采用**右扰动**：``R ← R * Exp(dtheta)``；
    - 平移扰动按载体系定义：``p ← p + R * drho``（与 GTSAM ``Pose3::Retract`` 局部坐标一致）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def hat(v: np.ndarray) -> np.ndarray:
    """三维向量 → 反对称矩阵（so(3) 生成元）。"""
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=float)


def vee(m: np.ndarray) -> np.ndarray:
    """反对称矩阵 → 三维向量。"""
    return np.array([m[2, 1], m[0, 2], m[1, 0]], dtype=float)


def so3_exp(omega: np.ndarray) -> np.ndarray:
    """旋转向量（axis-angle，rad）→ 旋转矩阵（Rodrigues 公式）。"""
    theta = float(np.linalg.norm(omega))
    if theta < 1e-12:
        return np.eye(3) + hat(omega)
    axis = omega / theta
    k = hat(axis)
    return np.eye(3) + np.sin(theta) * k + (1.0 - np.cos(theta)) * (k @ k)


def so3_log(rot: np.ndarray) -> np.ndarray:
    """旋转矩阵 → 旋转向量（rad）。"""
    cos_theta = (np.trace(rot) - 1.0) / 2.0
    cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
    theta = float(np.arccos(cos_theta))
    if theta < 1e-12:
        return vee(rot - rot.T) / 2.0
    if abs(np.pi - theta) < 1e-6:  # 接近 π：用对称部分恢复轴
        w = np.sqrt(np.maximum((np.diag(rot) + 1.0) / 2.0, 0.0))
        axis = w / (np.linalg.norm(w) + 1e-12)
        return axis * theta
    return vee(rot - rot.T) * (theta / (2.0 * np.sin(theta)))


def rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """ZYX 欧拉角（rad）→ 旋转矩阵，约定 R = Rz(yaw) @ Ry(pitch) @ Rx(roll)。"""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=float,
    )


def rot_to_rpy(rot: np.ndarray) -> tuple[float, float, float]:
    """旋转矩阵 → ZYX 欧拉角（rad）。

    返回:
        ``(roll, pitch, yaw)``，其中 ``yaw ∈ (-π, π]``。
    """
    pitch = float(-np.arcsin(np.clip(rot[2, 0], -1.0, 1.0)))
    roll = float(np.arctan2(rot[2, 1], rot[2, 2]))
    yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
    return roll, pitch, yaw


@dataclass(frozen=True)
class Pose:
    """刚体变换 ``T = (R, p)``：载体系 → 世界系。"""

    rot: np.ndarray
    pos: np.ndarray

    def __post_init__(self) -> None:
        if self.rot.shape != (3, 3):
            raise ValueError(f"旋转矩阵形状应为 (3,3)，实际为 {self.rot.shape}")
        if self.pos.shape != (3,):
            raise ValueError(f"平移向量形状应为 (3,)，实际为 {self.pos.shape}")

    def compose(self, other: "Pose") -> "Pose":
        """``self ∘ other``：``T_self * T_other``。"""
        return Pose(self.rot @ other.rot, self.rot @ other.pos + self.pos)

    def inverse(self) -> "Pose":
        rot_inv = self.rot.T
        return Pose(rot_inv, -rot_inv @ self.pos)

    def between(self, other: "Pose") -> "Pose":
        """相对位姿 ``T_i^{-1} * T_j``（平移项为 ``R_i^T (p_j - p_i)``）。"""
        return self.inverse().compose(other)

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        """批量变换 ``(N,3)`` 点。"""
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"点集形状应为 (N,3)，实际为 {pts.shape}")
        return pts @ self.rot.T + self.pos


def relative_pose(t_i: Pose, t_j: Pose) -> Pose:
    """``T_i^{-1} T_j``，即论文式 (13) 的正确形式。"""
    return t_i.between(t_j)


def body_velocity(vel_world: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """世界系速度 → 载体系速度（论文 v_lat / v_up 的来源）。"""
    return rot.T @ np.asarray(vel_world, dtype=float)


def se3_exp(xi: np.ndarray) -> Pose:
    """se(3) 指数映射，``xi = [rho(3), theta(3)]``（与 GTSAM 一致的顺序：先平移后旋转）。"""
    rho = np.asarray(xi[:3], dtype=float)
    theta = np.asarray(xi[3:], dtype=float)
    angle = float(np.linalg.norm(theta))
    if angle < 1e-8:  # 小角度：取一阶近似，避免 0/0
        rot = np.eye(3) + hat(theta) + 0.5 * (hat(theta) @ hat(theta))
        return Pose(rot, rho + 0.5 * hat(theta) @ rho)
    rot = so3_exp(theta)
    k = hat(theta / angle)
    v = np.eye(3) + (1.0 - np.cos(angle)) / angle * k + (1.0 - np.sin(angle) / angle) * (k @ k)
    return Pose(rot, v @ rho)


def se3_log(pose: Pose) -> np.ndarray:
    """se(3) 对数映射（逆映射），返回 ``[rho(3), theta(3)]``。

    使用左雅可比的逆 ``V^{-1} = I - 0.5[θ]× + (1 - θ sinθ / (2(1-cosθ)))[θ]×²/θ²``，
    小角度时退化为 ``I - 0.5[θ]× + [θ]×²/12``。
    """
    theta = so3_log(pose.rot)
    angle = float(np.linalg.norm(theta))
    if angle < 1e-8:
        v_inv = np.eye(3) - 0.5 * hat(theta) + (1.0 / 12.0) * (hat(theta) @ hat(theta))
        return np.concatenate([v_inv @ pose.pos, theta])
    coef = 1.0 - (angle * np.sin(angle)) / (2.0 * (1.0 - np.cos(angle)))
    theta_hat = hat(theta)
    v_inv = np.eye(3) - 0.5 * theta_hat + (coef / angle**2) * (theta_hat @ theta_hat)
    return np.concatenate([v_inv @ pose.pos, theta])
def retract(pose: "Pose", xi: np.ndarray) -> "Pose":
    """右扰动：``T ∘ Exp(ξ)``，其中 ``ξ = [θ(3), ρ(3)]``（角在前、平移在后）。

    本工程因子的局部坐标统一采用该顺序（与 GTSAM ``Pose3`` 的 [ω; v] 语义一致），
    而 :func:`se3_exp` 内部使用 ``[ρ; θ]``（先平移后旋转），故此处显式换序，
    避免两套顺序混用导致雅可比列错位。
    """
    x = np.asarray(xi, dtype=float)
    if x.size != 6:
        raise ValueError(f"局部坐标维度应为 6，实际 {x.size}")
    theta = x[:3]
    rho = x[3:]
    return pose.compose(se3_exp(np.concatenate([rho, theta])))
