# -*- coding: utf-8 -*-
"""数据接入子包：统一数据接口、滑窗构造与质量检查。

模块：
    - ``adapters``：``DatasetAdapter`` 协议、``SimulationAdapter``、``KittiRawAdapter``/``Rosbag2Adapter`` 占位、
      ``CalibrationProvider``、``GroundTruthProvider``；
    - ``windowing``：``(N,10,9)`` 滑窗与 ``[v_lat,v_up]`` 标签；
    - ``quality``：序列级质量检查与划分泄漏检查；
    - ``dataset``：序列级划分 → 滑窗 → 归一化统计 → 落盘。

纪律：
    - 划分以**完整序列**为单位（杜绝窗口级泄漏）；
    - 归一化统计量只由训练集计算；
    - 本包不读取仿真器私有格式，全部经适配器。
"""

from __future__ import annotations

from .adapters import (
    CalibrationProvider,
    DatasetAdapter,
    GroundTruthProvider,
    Rosbag2Adapter,
    SequenceData,
    SequenceMetadata,
    SimulationAdapter,
)
from .dataset import DatasetConfig, build_dataset
from .kitti import KittiRawAdapter, KittiRawConfig
from .quality import 质检配置, 检查项, check_sequence, check_split_leakage
from .windowing import (
    WindowingConfig,
    apply_normalization,
    build_windows,
    compute_normalization,
)

__all__ = [
    "CalibrationProvider",
    "DatasetAdapter",
    "DatasetConfig",
    "GroundTruthProvider",
    "KittiRawAdapter",
    "KittiRawConfig",
    "Rosbag2Adapter",
    "SequenceData",
    "SequenceMetadata",
    "SimulationAdapter",
    "WindowingConfig",
    "apply_normalization",
    "build_dataset",
    "build_windows",
    "check_sequence",
    "check_split_leakage",
    "compute_normalization",
    "检查项",
    "质检配置",
]
