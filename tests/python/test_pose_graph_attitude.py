# -*- coding: utf-8 -*-
"""姿态边回归测试（阶段 7 修复项）：验证姿态观测在「图初始化帧」下可解且不拖动位置。

背景：曾因把世界系真值姿态直接注入以首帧为单位阵的图，导致 σ 很小的姿态边与先验冲突，
整条轨迹被拖偏（ATE 从 2.3 m 恶化到 40 m 量级）。本测试锁定正确语义，防止回归。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

项目根 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(项目根 / "python"))

from nhc_lio.geometry.se3 import Pose, rot_to_rpy, so3_exp  # noqa: E402
from nhc_lio.optimization.pose_graph import AttitudeEdge, PoseGraph, solve  # noqa: E402


def test_姿态边可解且不改变平移() -> None:
    p0 = Pose(np.eye(3), np.zeros(3))
    p1 = Pose(np.eye(3), np.array([1.0, 0.0, 0.0]))
    yaw_target = 0.05
    graph = PoseGraph(
        poses=[p0, p1],
        odom_edges=[],
        nhc_edges=[],
        prior_index=0,
        prior_sigma=(1e-6,) * 6,
        attitude_edges=[
            AttitudeEdge(i=0, measurement_rot=np.eye(3), sigma=0.02),
            AttitudeEdge(i=1, measurement_rot=so3_exp(np.array([0.0, 0.0, yaw_target])), sigma=0.02),
        ],
    )
    solved, history = solve(graph, max_iterations=20, damping=1e-6, tolerance=1e-10, fd_epsilon=1e-6)
    assert history[-1] < 1e-8, f"姿态边未收敛：{history[-1]:.3e}"
    assert abs(rot_to_rpy(solved[0].rot)[2]) < 1e-6
    assert abs(rot_to_rpy(solved[1].rot)[2] - yaw_target) < 1e-3
    # 姿态约束不应把位置拖走
    assert np.allclose(solved[1].pos, np.array([1.0, 0.0, 0.0]), atol=1e-6)


def test_世界系姿态注入会造成冲突_说明必须变换到初始化帧() -> None:
    """反例：把世界系姿态（yaw=0.3）注入以单位阵初始化的图，与强先验冲突 → 残差不可忽略。"""
    p0 = Pose(np.eye(3), np.zeros(3))
    graph = PoseGraph(
        poses=[p0],
        odom_edges=[],
        nhc_edges=[],
        prior_index=0,
        prior_sigma=(1e-6,) * 6,
        attitude_edges=[AttitudeEdge(i=0, measurement_rot=so3_exp(np.array([0.0, 0.0, 0.3])), sigma=0.02)],
    )
    solved, history = solve(graph, max_iterations=20, damping=1e-6, tolerance=1e-10, fd_epsilon=1e-6)
    # 先验权重 1e12 远大于姿态 2500，位姿不会被拉走，但代价函数残留冲突
    assert history[-1] > 1.0, "冲突场景应留下可观测的残差（用于诊断）"
    assert abs(rot_to_rpy(solved[0].rot)[2]) < 1e-3
