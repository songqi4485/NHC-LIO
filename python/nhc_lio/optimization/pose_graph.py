# -*- coding: utf-8 -*-
"""SE(3) 位姿图 Gauss-Newton 求解器（自研复刻，见 DECISION_LOG D-003）。

为什么自研：本机 Windows/py3.12 无 GTSAM 轮子（实测 `pip download gtsam` 失败），
但 NHC 因子的数学正确性与融合效果可以在等价图优化上验证；C++ 侧仍按 GTSAM 因子实现。

图结构：
    - 节点：``Pose`` 列表（关键帧位姿）；
    - 里程计边：``BetweenFactor`` 等价物，残差 ``Log(ΔT^{-1} · T_i^{-1} T_j)``，6 维；
    - NHC 边：2 维残差（见 ``factors/nhc_factor.py``）；
    - 先验：固定在首节点（消除规范自由度）。

求解：``(JᵀWJ + λI) δ = −JᵀW r``，稀疏 LU；更新 ``T ← T ∘ Exp(δ)``（右扰动）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as spla

from ..factors.nhc_factor import NhcObservation, nhc_jacobians, nhc_residual
from ..geometry.se3 import Pose, retract, se3_log


@dataclass(frozen=True)
class OdomEdge:
    """里程计边（相邻关键帧相对位姿）。"""

    i: int
    j: int
    measurement: Pose
    sigma: tuple[float, float, float, float, float, float]


@dataclass(frozen=True)
class NhcEdge:
    """NHC 边（相邻关键帧速度约束）。"""

    i: int
    j: int
    tau: float
    observation: NhcObservation


@dataclass
class PoseGraph:
    """待求解的位姿图。"""

    poses: list[Pose]
    odom_edges: list[OdomEdge] = field(default_factory=list)
    nhc_edges: list[NhcEdge] = field(default_factory=list)
    prior_index: int = 0
    prior_sigma: tuple[float, float, float, float, float, float] = (1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4)

    @property
    def size(self) -> int:
        return len(self.poses)


def odometry_residual(pose_i: Pose, pose_j: Pose, measurement: Pose) -> np.ndarray:
    """6 维里程计残差。"""
    return se3_log(measurement.inverse().compose(pose_i.between(pose_j)))


def _numeric_jacobian(fn, pose_i: Pose, pose_j: Pose, epsilon: float) -> tuple[np.ndarray, np.ndarray]:
    """中心差分数值雅可比（对两条边的 6 维局部坐标）。"""
    r0 = fn(pose_i, pose_j)
    jac_i = np.zeros((r0.size, 6))
    jac_j = np.zeros((r0.size, 6))
    for k in range(6):
        delta = np.zeros(6)
        delta[k] = epsilon
        jac_i[:, k] = (fn(retract(pose_i, delta), pose_j) - fn(retract(pose_i, -delta), pose_j)) / (
            2.0 * epsilon
        )
        jac_j[:, k] = (fn(pose_i, retract(pose_j, delta)) - fn(pose_i, retract(pose_j, -delta))) / (
            2.0 * epsilon
        )
    return jac_i, jac_j


def solve(
    graph: PoseGraph,
    max_iterations: int,
    damping: float,
    tolerance: float,
    fd_epsilon: float,
    verbose: bool = False,
) -> tuple[list[Pose], list[float]]:
    """Gauss-Newton 求解，返回 (优化位姿, 每轮残差平方和)。"""
    poses = list(graph.poses)
    n = len(poses)
    if n == 0:
        raise ValueError("位姿图为空")
    prior = poses[graph.prior_index]
    history: list[float] = []

    for iteration in range(max_iterations):
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        rhs = np.zeros(6 * n)
        total_cost = 0.0

        def _accumulate(block_i: int, block_j: int, jac_i: np.ndarray, jac_j: np.ndarray, r: np.ndarray, w: np.ndarray) -> None:
            """把一条边的信息矩阵贡献累加到 H 与 b。"""
            nonlocal total_cost
            total_cost += float(r @ (w * r))
            wi = jac_i.T @ (w[:, None] * jac_i)
            if block_j == block_i:
                for a in range(6):
                    for b in range(6):
                        rows.append(6 * block_i + a)
                        cols.append(6 * block_i + b)
                        vals.append(wi[a, b])
            else:
                for a in range(6):
                    for b in range(6):
                        rows.append(6 * block_i + a)
                        cols.append(6 * block_i + b)
                        vals.append(wi[a, b])
                cross = jac_i.T @ (w[:, None] * jac_j)
                for a in range(6):
                    for b in range(6):
                        rows.append(6 * block_i + a)
                        cols.append(6 * block_j + b)
                        vals.append(cross[a, b])
                        rows.append(6 * block_j + b)
                        cols.append(6 * block_i + a)
                        vals.append(cross[a, b])
                wj = jac_j.T @ (w[:, None] * jac_j)
                for a in range(6):
                    for b in range(6):
                        rows.append(6 * block_j + a)
                        cols.append(6 * block_j + b)
                        vals.append(wj[a, b])
            rhs[6 * block_i : 6 * block_i + 6] -= jac_i.T @ (w * r)
            if block_j != block_i:
                rhs[6 * block_j : 6 * block_j + 6] -= jac_j.T @ (w * r)

        # 先验
        prior_w = np.array([1.0 / s**2 for s in graph.prior_sigma])
        r_prior = se3_log(prior.inverse().compose(poses[graph.prior_index]))
        jac_prior = np.eye(6)
        _accumulate(graph.prior_index, graph.prior_index, jac_prior, jac_prior, r_prior, prior_w)

        # 里程计边
        for edge in graph.odom_edges:
            pi, pj = poses[edge.i], poses[edge.j]
            fn = lambda a, b, m=edge.measurement: odometry_residual(a, b, m)  # noqa: E731
            jac_i, jac_j = _numeric_jacobian(fn, pi, pj, fd_epsilon)
            r = odometry_residual(pi, pj, edge.measurement)
            w = np.array([1.0 / s**2 for s in edge.sigma])
            _accumulate(edge.i, edge.j, jac_i, jac_j, r, w)

        # NHC 边
        for edge in graph.nhc_edges:
            pi, pj = poses[edge.i], poses[edge.j]
            r = nhc_residual(pi, pj, edge.tau, edge.observation)
            jac_i, jac_j = nhc_jacobians(pi, pj, edge.tau)
            w = np.array([1.0 / edge.observation.sigma_lat**2, 1.0 / edge.observation.sigma_up**2])
            _accumulate(edge.i, edge.j, jac_i, jac_j, r, w)

        history.append(total_cost)
        h = sparse.coo_matrix((vals, (rows, cols)), shape=(6 * n, 6 * n)).tocsc()
        h = h + damping * sparse.eye(6 * n, format="csc")
        delta = spla.spsolve(h, rhs)
        if not np.all(np.isfinite(delta)):
            raise RuntimeError("Gauss-Newton 求解出现非有限值（数值发散）")

        for idx in range(n):
            poses[idx] = retract(poses[idx], delta[6 * idx : 6 * idx + 6])

        if verbose:
            print(f"    第 {iteration + 1} 轮：残差平方和 {total_cost:.6e}")
        if float(np.linalg.norm(delta)) < tolerance:
            break

    return poses, history
