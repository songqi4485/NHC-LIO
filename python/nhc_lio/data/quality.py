# -*- coding: utf-8 -*-
"""数据质量检查：时间戳、频率、数值合法性、标签范围、点云字段、序列泄漏。

输出统一为 ``检查项`` 列表，每项含 ``名称 / 状态 / 详情``，状态取「通过 / 警告 / 失败」。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .adapters import SequenceData


@dataclass(frozen=True)
class 检查项:
    """单条检查结果。"""

    名称: str
    状态: str
    详情: str

    def to_dict(self) -> dict:
        return {"名称": self.名称, "状态": self.状态, "详情": self.详情}


@dataclass(frozen=True)
class 质检配置:
    """质量检查阈值（由 main() 显式给出）。"""

    expected_imu_rate_hz: float
    rate_tolerance_ratio: float
    max_abs_v_lat: float
    max_abs_v_up: float
    lidar_scans_expected: int
    lidar_period_s: float
    lidar_sample_frames: int


def check_sequence(data: SequenceData, config: 质检配置) -> list[检查项]:
    """检查单条序列。"""
    items: list[检查项] = []
    t = data.imu_time

    # 1) 时间戳单调与重复
    diff = np.diff(t)
    if np.any(diff <= 0):
        items.append(检查项("时间戳单调性", "失败", f"存在 {int(np.sum(diff <= 0))} 处非递增"))
    else:
        items.append(检查项("时间戳单调性", "通过", f"{t.size} 帧严格递增"))

    # 2) IMU 频率
    if t.size > 1:
        估计频率 = 1.0 / float(np.median(diff))
        相对误差 = abs(估计频率 - config.expected_imu_rate_hz) / config.expected_imu_rate_hz
        if 相对误差 > config.rate_tolerance_ratio:
            items.append(
                检查项("IMU 频率", "失败", f"估计 {估计频率:.1f} Hz，期望 {config.expected_imu_rate_hz:.0f} Hz")
            )
        else:
            items.append(检查项("IMU 频率", "通过", f"估计 {估计频率:.1f} Hz"))

    # 3) NaN / Inf
    有限 = (
        np.all(np.isfinite(data.imu_acc))
        and np.all(np.isfinite(data.imu_gyr))
        and np.all(np.isfinite(data.rpy))
        and np.all(np.isfinite(data.position))
        and np.all(np.isfinite(data.v_lat))
        and np.all(np.isfinite(data.v_up))
    )
    items.append(检查项("数值有限性", "通过" if 有限 else "失败", "无 NaN/Inf" if 有限 else "存在 NaN/Inf"))

    # 4) 标签范围
    lat_max = float(np.max(np.abs(data.v_lat)))
    up_max = float(np.max(np.abs(data.v_up)))
    标签ok = lat_max <= config.max_abs_v_lat and up_max <= config.max_abs_v_up
    items.append(
        检查项(
            "标签范围",
            "通过" if 标签ok else "警告",
            f"|v_lat|max={lat_max:.3f} m/s，|v_up|max={up_max:.3f} m/s",
        )
    )

    # 5) 标签与载体系速度一致（坐标系自检）
    一致 = np.allclose(data.v_lat, data.velocity_body[:, 1], atol=1e-9) and np.allclose(
        data.v_up, data.velocity_body[:, 2], atol=1e-9
    )
    items.append(
        检查项("标签坐标系一致性", "通过" if 一致 else "失败", "v_lat/v_up = 载体系 y/z 分量" if 一致 else "不一致")
    )

    # 6) 点云字段（抽样）
    if data.lidar_frames:
        抽样 = data.lidar_frames[: config.lidar_sample_frames]
        ring_ok = all(int(np.max(f["ring"])) < config.lidar_scans_expected for f in 抽样)
        time_ok = all(
            float(np.max(f["rel_time"])) < config.lidar_period_s + 1e-6
            and float(np.min(f["rel_time"])) >= 0.0
            for f in 抽样
        )
        items.append(
            检查项(
                "点云 ring/时间",
                "通过" if (ring_ok and time_ok) else "失败",
                f"抽样 {len(抽样)} 帧；ring<{config.lidar_scans_expected}={ring_ok}；时间∈[0,周期)={time_ok}",
            )
        )
    else:
        items.append(检查项("点云 ring/时间", "警告", "该序列未保存点云"))

    return items


def check_split_leakage(
    split_map: dict[str, str], windows_per_sequence: dict[str, int]
) -> list[检查项]:
    """检查训练/验证/测试划分是否存在序列级重叠。"""
    items: list[检查项] = []
    seen: dict[str, str] = {}
    duplicates: list[str] = []
    for seq_id, split in split_map.items():
        if seq_id in seen:
            duplicates.append(seq_id)
        seen[seq_id] = split
    if duplicates:
        items.append(检查项("划分唯一性", "失败", f"重复分配序列：{sorted(set(duplicates))}"))
    else:
        items.append(检查项("划分唯一性", "通过", f"{len(split_map)} 条序列各自唯一归属"))

    counts: dict[str, int] = {}
    for seq_id, split in split_map.items():
        counts[split] = counts.get(split, 0) + windows_per_sequence.get(seq_id, 0)
    empty = [split for split, n in counts.items() if n == 0]
    if empty:
        items.append(检查项("划分样本量", "失败", f"以下划分无样本：{empty}"))
    else:
        detail = "，".join(f"{k}:{v} 窗" for k, v in sorted(counts.items()))
        items.append(检查项("划分样本量", "通过", detail))
    return items
