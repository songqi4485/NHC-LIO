# -*- coding: utf-8 -*-
"""NHC 自适应噪声（论文式 16）与三种实验方案（NHC-LIO-I/II/III + Oracle）。

论文：``σ_NHC,x = v_od · ||Δd_a|| · S_Y``

- ``v_od``：点云匹配得到的前向速度（本工程取相邻关键帧位移/时间，或体坐标系 x 速度）；
- ``Δd_a``：相邻关键帧航向角变化（rad）；
- ``S_Y``：自适应尺度因子（超参数，论文未给数值 → 工程选择 U13）。

歧义处理（差异表 T-03）：论文文字称 σ 为 "noise variance"，符号却为 σ。本工程按
**标准差**实现，协方差 = σ²；若把原式当方差，则信息矩阵权重将差一个平方量级。

防奇异（差异表 T-04）：原式在静止/直行时趋于 0，会导致信息矩阵奇异。本工程采用

    σ = clip(σ_min + v_od · |Δd_a| · S_Y, σ_min, σ_max)

``σ_min``、``σ_max``、``S_Y`` 全部由调用方（main()）显式给出。
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class NhcNoiseConfig:
    """NHC 噪声配置（全部显式）。"""

    sigma_min: float          # m/s，下界（防奇异）
    sigma_max: float          # m/s，上界（防约束失效）
    scale_y: float            # S_Y，自适应尺度
    fixed_sigma_lat: float    # 固定噪声模式的横向 σ（NHC-LIO-II）
    fixed_sigma_up: float     # 固定噪声模式的垂向 σ（NHC-LIO-II）

    def __post_init__(self) -> None:
        for name, val in (
            ("sigma_min", self.sigma_min),
            ("sigma_max", self.sigma_max),
            ("scale_y", self.scale_y),
            ("fixed_sigma_lat", self.fixed_sigma_lat),
            ("fixed_sigma_up", self.fixed_sigma_up),
        ):
            if not math.isfinite(val):
                raise ValueError(f"NHC 噪声配置参数 {name} 必须为有限值，实际为 {val}")
        if self.sigma_min <= 0.0:
            raise ValueError("σ_min 必须为正，否则信息矩阵奇异")
        if self.sigma_max < self.sigma_min:
            raise ValueError("σ_max 必须≥ σ_min")
        if self.scale_y <= 0.0:
            raise ValueError("自适应尺度 S_Y 必须为正")
        if self.fixed_sigma_lat <= 0.0 or self.fixed_sigma_up <= 0.0:
            raise ValueError("固定噪声标准差 fixed_sigma_lat / fixed_sigma_up 必须为正")


def adaptive_sigma(v_od: float, delta_heading: float, config: NhcNoiseConfig) -> tuple[float, float]:
    """按论文式 (16) + 上下限截断计算 ``(σ_lat, σ_up)``。"""
    if not (math.isfinite(v_od) and math.isfinite(delta_heading)):
        raise ValueError(
            f"自适应噪声输入必须为有限值：v_od={v_od}, delta_heading={delta_heading}"
        )
    raw = abs(float(v_od)) * abs(float(delta_heading)) * config.scale_y
    sigma = min(max(config.sigma_min + raw, config.sigma_min), config.sigma_max)
    return sigma, sigma


def fixed_sigma(config: NhcNoiseConfig) -> tuple[float, float]:
    """固定噪声（NHC-LIO-II / 消融）。"""
    return config.fixed_sigma_lat, config.fixed_sigma_up


def zero_velocity_sigma(config: NhcNoiseConfig) -> tuple[float, float]:
    """传统 NHC（NHC-LIO-I）：速度取零，噪声取保守固定值。"""
    return config.fixed_sigma_lat, config.fixed_sigma_up


def sigma_to_variance(sigma: float) -> float:
    """标准差 → 方差（显式换算，避免歧义）。"""
    return float(sigma) ** 2
