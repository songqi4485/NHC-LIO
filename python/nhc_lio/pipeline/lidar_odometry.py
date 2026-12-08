# -*- coding: utf-8 -*-
"""轻量 LiDAR 里程计（ICP），作为无 ROS 2 环境下的**工程替代前端**。

定位说明（必须如实标注）：
    - 本模块**不是** LIO-SAM 的扫描匹配前端（无法编译 LIO-SAM，见 BLOCKERS B1）；
    - 它用「点到点 ICP + 体素降采样 + 由 IMU 提供的初始猜测」复现「相邻关键帧相对位姿」这一接口，
      使位姿图 / NHC 因子可在相同数据上做对照实验；
    - 所有使用该前端的实验结论必须注明「Python ICP 前端（替代 LIO-SAM 前端）」。

ICP 约定：求 ``ΔT`` 使 ``ΔT · p_src ≈ p_dst``；用于里程计时 source=新帧、target=上一帧，
因此 ``ΔT = T_i^{-1} T_j`` 与论文式 (20) 语义一致。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ..geometry.se3 import Pose


@dataclass(frozen=True)
class IcpConfig:
    """ICP 参数（全部由 main() 显式给出）。"""

    voxel_size: float          # 降采样体素（m）
    max_iterations: int
    max_correspondence: float  # 最近邻距离上限（m）
    min_inliers: int           # 少于该内点数视为失败
    convergence: float         # 平移增量收敛阈值（m）


def voxel_downsample(points: np.ndarray, voxel: float) -> np.ndarray:
    """体素中心降采样（保留 xyz）。"""
    if points.size == 0:
        return points
    keys = np.floor(points[:, :3] / voxel).astype(np.int64)
    _, index = np.unique(keys, axis=0, return_index=True)
    return points[index]


def _kabsch(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """最小二乘刚体变换（SVD），返回 (R, t) 使 ``R·src + t ≈ dst``。"""
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    h = (src - src_mean).T @ (dst - dst_mean)
    u, _, vt = np.linalg.svd(h)
    d = np.eye(3)
    if np.linalg.det(vt.T @ u.T) < 0:
        d[-1, -1] = -1.0
    rot = vt.T @ d @ u.T
    trans = dst_mean - rot @ src_mean
    return rot, trans


def icp_align(
    source: np.ndarray,
    target: np.ndarray,
    initial: Pose,
    config: IcpConfig,
) -> tuple[Pose, float, float]:
    """执行 ICP，返回 (相对位姿, 内点比例, 平均残差 m)。

    参数:
        source: 新帧点云（N,3+），变换到 target 坐标系求相对位姿；
        target: 上一帧点云（M,3+）；
        initial: 初始猜测（常量速度模型）。
    """
    if source.shape[0] < config.min_inliers or target.shape[0] < config.min_inliers:
        raise ValueError(f"点云点数不足：source={source.shape[0]}，target={target.shape[0]}")

    src = voxel_downsample(source, config.voxel_size)[:, :3]
    dst = voxel_downsample(target, config.voxel_size)[:, :3]
    tree = cKDTree(dst)

    rot = initial.rot.copy()
    trans = initial.pos.copy()
    inlier_ratio = 0.0
    mean_residual = float("inf")

    for _ in range(config.max_iterations):
        moved = src @ rot.T + trans
        dist, idx = tree.query(moved, k=1)
        mask = dist < config.max_correspondence
        if int(mask.sum()) < config.min_inliers:
            raise RuntimeError(
                f"ICP 内点不足：{int(mask.sum())} < {config.min_inliers}，请检查初始猜测或降采样参数"
            )
        d_rot, d_trans = _kabsch(moved[mask], dst[idx[mask]])
        rot = d_rot @ rot
        trans = d_rot @ trans + d_trans
        inlier_ratio = float(mask.mean())
        mean_residual = float(dist[mask].mean())
        if float(np.linalg.norm(d_trans)) < config.convergence:
            break

    return Pose(rot, trans), inlier_ratio, mean_residual
