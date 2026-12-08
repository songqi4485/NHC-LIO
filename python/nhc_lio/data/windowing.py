# -*- coding: utf-8 -*-
"""滑窗样本构造：把序列 IMU/姿态/速度切成 ``(N, 10, 9)`` 输入与 ``(N, 2)`` 标签。

约定（任务书阶段四）：
    输入通道顺序：``[ax, ay, az, wx, wy, wz, roll, pitch, yaw]``；
    标签：``[v_lat, v_up]``（载体系 y 左、z 上，m/s）；
    标签对齐：取窗口**末帧**对应时刻的速度（论文未明确，登记为工程选择 U9）。

纪律：
    - 窗口**只能在单条序列内部**滑动，绝不跨序列拼接（防泄漏）；
    - 去偏置开关由配置决定，输入是否已经去偏置会影响 C++ 侧一致性，必须与训练配置一起记录。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .adapters import SequenceData


@dataclass(frozen=True)
class WindowingConfig:
    """滑窗参数（全部由 main() 显式给出）。"""

    window_size: int          # 论文 W=10
    stride: int               # 工程选择 U8：1 帧
    use_bias_correction: bool  # 是否用零偏真值/估计去偏置
    label_offset: int         # 0 = 窗口末帧；>0 表示向后偏移的帧数


def build_windows(sequence: SequenceData, config: WindowingConfig) -> dict[str, np.ndarray]:
    """构造单条序列的滑窗样本。"""
    n = sequence.size
    if n <= config.window_size + config.label_offset:
        raise ValueError(f"序列 {sequence.metadata.sequence_id} 过短（{n} 帧），无法构造滑窗")

    acc = sequence.imu_acc_corrected if config.use_bias_correction else sequence.imu_acc
    gyr = sequence.imu_gyr_corrected if config.use_bias_correction else sequence.imu_gyr
    features = np.column_stack([acc, gyr, sequence.rpy]).astype(np.float32)  # (N,9)

    starts = np.arange(0, n - config.window_size - config.label_offset + 1, config.stride)
    x = np.stack([features[s : s + config.window_size] for s in starts], axis=0)
    label_index = starts + config.window_size - 1 + config.label_offset
    y = np.stack([sequence.v_lat[label_index], sequence.v_up[label_index]], axis=1).astype(np.float32)

    return {
        "x": x,
        "y": y,
        "time": sequence.imu_time[label_index].astype(np.float64),
        "index": label_index.astype(np.int64),
    }


def compute_normalization(x: np.ndarray) -> dict[str, list[float]]:
    """按通道统计训练集均值/标准差（仅用于训练集，避免泄漏）。"""
    if x.ndim != 3:
        raise ValueError(f"输入应为 (N,W,C)，实际 {x.shape}")
    flat = x.reshape(-1, x.shape[-1]).astype(np.float64)
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return {"mean": mean.tolist(), "std": std.tolist()}


def apply_normalization(x: np.ndarray, stats: dict[str, list[float]]) -> np.ndarray:
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    return ((x - mean) / std).astype(np.float32)
