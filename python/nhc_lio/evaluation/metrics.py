# -*- coding: utf-8 -*-
"""轨迹评估指标：ATE、RPE、高程漂移、单位距离漂移。

对齐策略（任务书要求显式声明）：
    - 默认 **固定首帧对齐**（``T_gt[0] · T_est[0]^{-1}``），不使用 Umeyama 自由对齐，
      以免用「最近轨迹对齐」掩盖真实漂移；
    - 如需自由对齐，调用 ``umeyama_align`` 并在报告中注明。

单位：长度 m、角度 rad（报告中换算为 ° 时单独标注）。
"""

from __future__ import annotations

import numpy as np


def _as_positions(traj: np.ndarray) -> np.ndarray:
    if traj.ndim != 2 or traj.shape[1] != 3:
        raise ValueError(f"轨迹应为 (N,3)，实际 {traj.shape}")
    return traj


def fixed_first_alignment(est_poses: np.ndarray, gt_poses: np.ndarray) -> np.ndarray:
    """把估计轨迹按首帧位姿对齐到真值坐标系，返回对齐后的估计位姿 (N,4,4)。"""
    if est_poses.shape != gt_poses.shape:
        raise ValueError(f"轨迹长度不一致：{est_poses.shape} vs {gt_poses.shape}")
    align = gt_poses[0] @ np.linalg.inv(est_poses[0])
    return np.einsum("ij,njk->nik", align, est_poses)


def absolute_trajectory_error(
    est_poses: np.ndarray, gt_poses: np.ndarray, alignment: str
) -> dict:
    """ATE（平移）统计：RMSE / 均值 / 最大，以及高程方向 RMSE / 最大。"""
    if alignment not in ("fixed_first", "umeyama"):
        raise ValueError(f"未知对齐方式：{alignment}")
    est = fixed_first_alignment(est_poses, gt_poses) if alignment == "fixed_first" else umeyama_align(est_poses, gt_poses)
    err = est[:, :3, 3] - gt_poses[:, :3, 3]
    norm = np.linalg.norm(err, axis=1)
    return {
        "alignment": alignment,
        "ATE_RMSE": float(np.sqrt(np.mean(norm**2))),
        "ATE_Mean": float(np.mean(norm)),
        "ATE_Max": float(np.max(norm)),
        "高程_RMSE": float(np.sqrt(np.mean(err[:, 2] ** 2))),
        "高程_Max": float(np.max(np.abs(err[:, 2]))),
        "平移误差序列": norm,
    }


def relative_pose_error(
    est_poses: np.ndarray, gt_poses: np.ndarray, delta: int, alignment: str
) -> dict:
    """RPE：相邻 ``delta`` 帧之间相对位姿的平移与旋转误差。"""
    est = fixed_first_alignment(est_poses, gt_poses) if alignment == "fixed_first" else umeyama_align(est_poses, gt_poses)
    n = est.shape[0]
    if n <= delta:
        raise ValueError(f"轨迹过短：{n} 帧，delta={delta}")
    trans_err = []
    rot_err = []
    for i in range(n - delta):
        rel_est = np.linalg.inv(est[i]) @ est[i + delta]
        rel_gt = np.linalg.inv(gt_poses[i]) @ gt_poses[i + delta]
        delta_t = np.linalg.inv(rel_gt) @ rel_est
        trans_err.append(float(np.linalg.norm(delta_t[:3, 3])))
        rot_err.append(float(np.arccos(np.clip((np.trace(delta_t[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))))
    return {
        "RPE_平移_RMSE": float(np.sqrt(np.mean(np.square(trans_err)))),
        "RPE_旋转_RMSE_rad": float(np.sqrt(np.mean(np.square(rot_err)))),
        "RPE_旋转_RMSE_deg": float(np.degrees(np.sqrt(np.mean(np.square(rot_err))))),
    }


def path_length(positions: np.ndarray) -> float:
    """轨迹长度（m）。"""
    pos = _as_positions(positions)
    return float(np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1)))


def drift_per_meter(est_poses: np.ndarray, gt_poses: np.ndarray, alignment: str) -> float:
    """单位距离漂移（终点误差 / 真值路径长度，m/m）。"""
    est = fixed_first_alignment(est_poses, gt_poses) if alignment == "fixed_first" else umeyama_align(est_poses, gt_poses)
    终点误差 = float(np.linalg.norm(est[-1, :3, 3] - gt_poses[-1, :3, 3]))
    总长度 = max(path_length(gt_poses[:, :3, 3]), 1e-6)
    return 终点误差 / 总长度


def umeyama_align(est_poses: np.ndarray, gt_poses: np.ndarray) -> np.ndarray:
    """Umeyama 最小二乘对齐（**非默认**，使用时必须在报告中注明）。"""
    src = est_poses[:, :3, 3]
    dst = gt_poses[:, :3, 3]
    均值_s = src.mean(axis=0)
    均值_d = dst.mean(axis=0)
    cov = (dst - 均值_d).T @ (src - 均值_s) / src.shape[0]
    u, s, vt = np.linalg.svd(cov)
    d = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[-1, -1] = -1.0
    rot = u @ d @ vt
    scale = float(np.trace(np.diag(s) @ d) / max(np.mean(np.sum((src - 均值_s) ** 2, axis=1)), 1e-12))
    trans = 均值_d - scale * rot @ 均值_s
    out = est_poses.copy()
    out[:, :3, :3] = rot @ est_poses[:, :3, :3]
    out[:, :3, 3] = scale * est_poses[:, :3, 3] @ rot.T + trans
    return out
