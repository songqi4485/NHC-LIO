# -*- coding: utf-8 -*-
"""优化子包：SE(3) 位姿图 Gauss-Newton 求解器（GTSAM 不可用时的等价复刻，D-003）。"""

from __future__ import annotations

from .pose_graph import NhcEdge, OdomEdge, PoseGraph, odometry_residual, solve

__all__ = ["NhcEdge", "OdomEdge", "PoseGraph", "odometry_residual", "solve"]
