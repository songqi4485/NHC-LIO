# -*- coding: utf-8 -*-
"""端到端流水线：轻量 ICP 前端 + 位姿图联合优化（Python 等价链路）。

诚实边界：前端为点到点 ICP（工程替代），不是 LIO-SAM 的 scan-to-map 前端。
"""

from __future__ import annotations

from .e2e import (
    Keyframe,
    PipelineConfig,
    build_keyframes,
    prepare_odometry,
    run_variant,
    truth_trajectory,
)
from .lidar_odometry import IcpConfig, icp_align, voxel_downsample

__all__ = [
    "IcpConfig",
    "Keyframe",
    "PipelineConfig",
    "build_keyframes",
    "icp_align",
    "prepare_odometry",
    "run_variant",
    "truth_trajectory",
    "voxel_downsample",
]
