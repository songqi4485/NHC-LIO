# -*- coding: utf-8 -*-
"""多地形高程场与摩擦场（解析可微，供车辆动力学与 LiDAR 仿真共用）。

设计要点：
    1. 每个地形分量都提供**解析梯度**，避免有限差分带来的噪声进入悬架激励；
    2. 所有可调参数（坡角、凸起高度、粗糙度、摩擦系数）由场景配置显式传入，类内不设默认值；
    3. 高程单位 m，坐标单位 m，摩擦系数无量纲。

地形清单（任务书要求 ≥4 类，本模块覆盖 8 类）：
    ``FlatTerrain`` 平坦 · ``SlopeTerrain`` 连续坡道 · ``CrossSlopeTerrain`` 横坡 ·
    ``SpeedBumpTerrain`` 减速带 · ``RoughTerrain`` 连续起伏 · ``IrregularTerrain`` 不规则路面 ·
    ``FrictionPatchTerrain`` 低附着路段 · ``CompositeTerrain`` 复合（以上叠加）
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


class HeightComponent(Protocol):
    """高程分量：值 + 解析梯度 + 名称。"""

    name: str

    def height(self, x: np.ndarray, y: np.ndarray) -> np.ndarray: ...

    def gradient(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...


@dataclass(frozen=True)
class FlatTerrain:
    """平坦路面（基准高程）。"""

    base_height: float
    name: str = "平坦路面"

    def height(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.full_like(np.asarray(x, dtype=float), self.base_height)

    def gradient(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        zero = np.zeros_like(np.asarray(x, dtype=float))
        return zero, zero


@dataclass(frozen=True)
class SlopeTerrain:
    """连续纵坡：h = grade * (x cosψ + y sinψ)。grade 为 tan(坡度)。"""

    grade: float
    heading_rad: float
    name: str = "连续坡道"

    def _s(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.asarray(x, float) * math.cos(self.heading_rad) + np.asarray(y, float) * math.sin(
            self.heading_rad
        )

    def height(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.grade * self._s(x, y)

    def gradient(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        shape = np.asarray(x, float).shape
        gx = np.full(shape, self.grade * math.cos(self.heading_rad))
        gy = np.full(shape, self.grade * math.sin(self.heading_rad))
        return gx, gy


@dataclass(frozen=True)
class CrossSlopeTerrain:
    """横坡（路拱）：h = grade_cross * y，用于产生持续侧倾与侧向重力分量。"""

    cross_grade: float
    name: str = "横坡"

    def height(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.cross_grade * np.asarray(y, float)

    def gradient(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        shape = np.asarray(x, float).shape
        return np.zeros(shape), np.full(shape, self.cross_grade)


@dataclass(frozen=True)
class SpeedBumpTerrain:
    """周期性减速带：半余弦凸起，沿 x 方向等间距布置。"""

    bump_height: float
    bump_width: float
    spacing: float
    name: str = "减速带"

    def _phase(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        return np.mod(x, self.spacing)

    def height(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        phase = self._phase(x)
        inside = phase <= self.bump_width
        h = np.where(
            inside,
            0.5 * self.bump_height * (1.0 - np.cos(2.0 * math.pi * phase / self.bump_width)),
            0.0,
        )
        return h

    def gradient(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        phase = self._phase(x)
        inside = phase <= self.bump_width
        dh = np.where(
            inside,
            0.5 * self.bump_height * (2.0 * math.pi / self.bump_width) * np.sin(
                2.0 * math.pi * phase / self.bump_width
            ),
            0.0,
        )
        return dh, np.zeros_like(dh)


@dataclass(frozen=True)
class RoughTerrain:
    """连续起伏：多波长正弦叠加，模拟铺装不平度。"""

    amplitudes: tuple[float, ...]
    wavelengths: tuple[float, ...]
    phases: tuple[float, ...]
    name: str = "连续起伏"

    def __post_init__(self) -> None:
        if not (len(self.amplitudes) == len(self.wavelengths) == len(self.phases)):
            raise ValueError("粗糙度参数长度不一致")

    def height(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        out = np.zeros_like(x)
        for a, lam, phi in zip(self.amplitudes, self.wavelengths, self.phases):
            out = out + a * np.sin(2.0 * math.pi * x / lam + phi)
        return out

    def gradient(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, float)
        out = np.zeros_like(x)
        for a, lam, phi in zip(self.amplitudes, self.wavelengths, self.phases):
            out = out + a * (2.0 * math.pi / lam) * np.cos(2.0 * math.pi * x / lam + phi)
        return out, np.zeros_like(out)


@dataclass(frozen=True)
class IrregularTerrain:
    """不规则路面：二维正弦格栅（横向也起伏），用于横滚激励。"""

    amplitude: float
    lambda_x: float
    lambda_y: float
    phase: float
    name: str = "不规则路面"

    def height(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        return self.amplitude * np.sin(2.0 * math.pi * x / self.lambda_x + self.phase) * np.cos(
            2.0 * math.pi * y / self.lambda_y
        )

    def gradient(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        gx = (
            self.amplitude
            * (2.0 * math.pi / self.lambda_x)
            * np.cos(2.0 * math.pi * x / self.lambda_x + self.phase)
            * np.cos(2.0 * math.pi * y / self.lambda_y)
        )
        gy = (
            -self.amplitude
            * (2.0 * math.pi / self.lambda_y)
            * np.sin(2.0 * math.pi * x / self.lambda_x + self.phase)
            * np.sin(2.0 * math.pi * y / self.lambda_y)
        )
        return gx, gy


@dataclass(frozen=True)
class FrictionField:
    """摩擦系数场：基准值 + 若干矩形低附着区（沿 x 方向的区间）。"""

    nominal: float
    patches: tuple[tuple[float, float, float], ...]  # (x_start, x_end, mu_inside)
    name: str = "摩擦场"

    def friction(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        mu = np.full_like(x, self.nominal)
        for x0, x1, mu_in in self.patches:
            mu = np.where((x >= x0) & (x < x1), mu_in, mu)
        return mu


@dataclass(frozen=True)
class ObstacleField:
    """环境竖直结构（电线杆 / 围墙），为 LiDAR 提供水平方向的强约束。

    背景：只有地面点的世界会导致点到点 ICP 在水平面内滑动（观测退化），
    因此仿真场景必须包含竖直结构，否则 LiDAR 里程计不可观。
    """

    poles: tuple[tuple[float, float, float, float], ...] = ()   # (x, y, 半径, 高度)
    walls: tuple[tuple[float, float], ...] = ()                 # (y 位置, 高度)

    def inside(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """点是否落在任一障碍物内部（用于光线求交）。"""
        hit = np.zeros_like(np.asarray(x, dtype=float), dtype=bool)
        for px, py, r, h in self.poles:
            hit |= ((x - px) ** 2 + (y - py) ** 2 <= r * r) & (z <= h)
        for wy, h in self.walls:
            hit |= (np.abs(y - wy) <= 0.5) & (z <= h)
        return hit


@dataclass(frozen=True)
class TerrainField:
    """地形总场：高程分量叠加 + 摩擦场 + 可选竖直障碍物。"""

    components: tuple[HeightComponent, ...]
    friction_field: FrictionField
    description: str
    obstacles: ObstacleField | None = None

    def height(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        total = np.zeros_like(np.asarray(x, dtype=float))
        for comp in self.components:
            total = total + comp.height(x, y)
        return total

    def gradient(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gx = np.zeros_like(np.asarray(x, dtype=float))
        gy = np.zeros_like(np.asarray(x, dtype=float))
        for comp in self.components:
            cx, cy = comp.gradient(x, y)
            gx = gx + cx
            gy = gy + cy
        return gx, gy

    def friction(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.friction_field.friction(x, y)

    def slope_angles(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """返回 ``(沿 x 的坡度角, 沿 y 的坡度角)``，单位 rad。"""
        gx, gy = self.gradient(x, y)
        return np.arctan(gx), np.arctan(gy)


@dataclass(frozen=True)
class TerrainCatalog:
    """多地形目录：名称 → 地形场，供场景生成器按名称取用。"""

    fields: dict[str, TerrainField] = field(default_factory=dict)

    def get(self, name: str) -> TerrainField:
        if name not in self.fields:
            raise KeyError(f"未注册的地形：{name}；可用地形：{sorted(self.fields)}")
        return self.fields[name]


#: 复合地形即「多高程分量 + 摩擦场」的叠加（避免重复定义同名类）
CompositeTerrain = TerrainField

