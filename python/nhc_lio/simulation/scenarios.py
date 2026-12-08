# -*- coding: utf-8 -*-
"""多地形场景：地形目录、参考路线、路线跟踪控制器与场景配置。

组成：
    1. :func:`build_terrain_catalog` —— 8 类地形（平坦/纵坡/横坡/减速带/起伏/不规则/低附着/复合）；
    2. :class:`Route` + :class:`PurePursuitController` —— 纯跟踪横向控制 + 曲率限速的速度控制；
    3. :class:`ScenarioConfig` —— 每条序列的完整配置（地形、路线、车速、种子、传感器、时长）。

所有可调参数由 ``ScenarioConfig`` 与 ``scripts/run_simulation.py::main()`` 显式给出。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .sensors import ImuParams, LidarParams, SensorMount
from .terrain import (
    ObstacleField,
    CrossSlopeTerrain,
    FlatTerrain,
    FrictionField,
    IrregularTerrain,
    RoughTerrain,
    SlopeTerrain,
    SpeedBumpTerrain,
    TerrainCatalog,
    TerrainField,
)
from .vehicle import Control, VehicleParams, VehicleState


def build_terrain_catalog() -> TerrainCatalog:
    """构造 8 类地形（参数为工程取值，对应任务书阶段三「三、地形」）。"""
    fields: dict[str, TerrainField] = {
        "flat": TerrainField(
            components=(FlatTerrain(base_height=0.0),),
            friction_field=FrictionField(nominal=0.85, patches=()),
            description="平坦沥青路面，μ=0.85",
        ),
        "slope": TerrainField(
            components=(SlopeTerrain(grade=0.10, heading_rad=0.0),),
            friction_field=FrictionField(nominal=0.85, patches=()),
            description="10% 连续上坡（5.7°）",
        ),
        "slope_down": TerrainField(
            components=(SlopeTerrain(grade=-0.08, heading_rad=0.0),),
            friction_field=FrictionField(nominal=0.85, patches=()),
            description="8% 连续下坡（-4.6°）",
        ),
        "cross_slope": TerrainField(
            components=(CrossSlopeTerrain(cross_grade=0.06),),
            friction_field=FrictionField(nominal=0.85, patches=()),
            description="6% 横坡（路拱），持续侧倾激励",
        ),
        "speed_bump": TerrainField(
            components=(SpeedBumpTerrain(bump_height=0.08, bump_width=1.2, spacing=12.0),),
            friction_field=FrictionField(nominal=0.85, patches=()),
            description="周期性减速带（高 8 cm，间距 12 m）",
        ),
        "rough": TerrainField(
            components=(
                RoughTerrain(
                    amplitudes=(0.025, 0.012, 0.006),
                    wavelengths=(6.0, 2.3, 0.9),
                    phases=(0.0, 1.1, 2.3),
                ),
            ),
            friction_field=FrictionField(nominal=0.80, patches=()),
            description="连续起伏路面（多波长叠加）",
        ),
        "irregular": TerrainField(
            components=(
                IrregularTerrain(amplitude=0.02, lambda_x=4.0, lambda_y=2.5, phase=0.7),
                RoughTerrain(amplitudes=(0.01,), wavelengths=(1.7,), phases=(0.5,)),
            ),
            friction_field=FrictionField(nominal=0.75, patches=()),
            description="不规则路面（二维起伏 + 短波粗糙度）",
        ),
        "low_friction": TerrainField(
            components=(FlatTerrain(base_height=0.0),),
            friction_field=FrictionField(nominal=0.85, patches=((30.0, 90.0, 0.30),)),
            description="低附着路段（30~90 m，μ=0.30）",
        ),
        "composite": TerrainField(
            components=(
                SlopeTerrain(grade=0.06, heading_rad=0.0),
                SpeedBumpTerrain(bump_height=0.06, bump_width=1.0, spacing=14.0),
                RoughTerrain(amplitudes=(0.015, 0.008), wavelengths=(5.0, 1.8), phases=(0.2, 1.7)),
            ),
            friction_field=FrictionField(nominal=0.80, patches=((40.0, 70.0, 0.45),)),
            description="复合道路（坡道 + 减速带 + 起伏 + 局部低附着）",
        ),
    }
    return TerrainCatalog(fields=fields)


@dataclass(frozen=True)
class Route:
    """参考路线：折线航点（世界系 x,y）。"""

    waypoints: np.ndarray  # (M,2)
    name: str

    def __post_init__(self) -> None:
        if self.waypoints.ndim != 2 or self.waypoints.shape[1] != 2:
            raise ValueError("航点形状应为 (M,2)")

    def closest_index(self, x: float, y: float) -> int:
        d = np.hypot(self.waypoints[:, 0] - x, self.waypoints[:, 1] - y)
        return int(np.argmin(d))

    def point_at(self, index: int) -> np.ndarray:
        return self.waypoints[min(index, self.waypoints.shape[0] - 1)]

    def curvature(self, index: int) -> float:
        """三点曲率（1/m）。"""
        i0 = max(index - 1, 0)
        i1 = index
        i2 = min(index + 1, self.waypoints.shape[0] - 1)
        p0, p1, p2 = self.waypoints[i0], self.waypoints[i1], self.waypoints[i2]
        a = float(np.linalg.norm(p1 - p0))
        b = float(np.linalg.norm(p2 - p1))
        c = float(np.linalg.norm(p2 - p0))
        if a < 1e-6 or b < 1e-6 or c < 1e-6:
            return 0.0
        s = 0.5 * (a + b + c)
        面积 = max(s * (s - a) * (s - b) * (s - c), 0.0) ** 0.5
        return 0.0 if 面积 < 1e-12 else 4.0 * 面积 / (a * b * c)


@dataclass(frozen=True)
class ControllerParams:
    """路线跟踪控制器参数。"""

    lookahead: float           # m
    max_lateral_accel: float   # m/s²（曲率限速）
    max_speed: float           # m/s
    min_speed: float           # m/s
    speed_kp: float            # 1/s
    throttle_gain: float
    brake_gain: float
    wheelbase: float           # m


def track_control(
    state: VehicleState, route: Route, params: ControllerParams
) -> tuple[Control, float]:
    """纯跟踪 + 曲率限速，返回 (控制量, 目标速度)。"""
    idx = route.closest_index(state.x, state.y)
    # 前视点：沿路线向前推进 lookahead 距离
    距离累计 = 0.0
    目标索引 = idx
    while 目标索引 < route.waypoints.shape[0] - 1 and 距离累计 < params.lookahead:
        距离累计 += float(
            np.linalg.norm(route.waypoints[目标索引 + 1] - route.waypoints[目标索引])
        )
        目标索引 += 1
    目标点 = route.point_at(目标索引)

    dx = float(目标点[0] - state.x)
    dy = float(目标点[1] - state.y)
    局部x = math.cos(-state.yaw) * dx - math.sin(-state.yaw) * dy
    局部y = math.sin(-state.yaw) * dx + math.cos(-state.yaw) * dy
    前视距离 = max(math.hypot(局部x, 局部y), 1e-3)
    曲率 = 2.0 * 局部y / (前视距离**2)
    转角 = math.atan(params.wheelbase * 曲率)

    # 曲率限速：v ≤ sqrt(a_lat / |κ|)
    κ路线 = abs(route.curvature(idx))
    if κ路线 > 1e-6:
        限速 = math.sqrt(params.max_lateral_accel / κ路线)
    else:
        限速 = params.max_speed
    目标速度 = max(params.min_speed, min(params.max_speed, 限速))

    e_v = 目标速度 - state.vx
    油门 = max(0.0, min(1.0, params.throttle_gain * max(e_v, 0.0) * params.speed_kp))
    制动 = max(0.0, min(1.0, params.brake_gain * max(-e_v, 0.0) * params.speed_kp))
    return Control(throttle=油门, brake=制动, steering=转角), 目标速度


@dataclass(frozen=True)
class ScenarioConfig:
    """单条仿真序列的完整配置。"""

    sequence_id: str
    terrain_key: str
    route: Route
    duration: float            # s
    initial_speed: float       # m/s
    dt: float                  # s（动力学积分步长）
    seed: int
    vehicle: VehicleParams
    controller: ControllerParams
    imu: ImuParams
    lidar: LidarParams
    sensor_mount: SensorMount
    lidar_subsample: int       # 每隔多少帧保存一次点云（控制磁盘体积）


def _integrate_path(segments: tuple[tuple[float, float], ...], step: float) -> np.ndarray:
    """按「段长 + 曲率」积分生成折线路径（起点在世界原点、朝向 +x）。"""
    点列表: list[tuple[float, float]] = []
    x = y = yaw = 0.0
    for 段长, 曲率 in segments:
        步数 = max(int(段长 / step), 2)
        for _ in range(步数):
            点列表.append((x, y))
            x += math.cos(yaw) * step
            y += math.sin(yaw) * step
            yaw += 曲率 * step
    return np.array(点列表, dtype=float)


def build_routes(length: float = 260.0, curve_radius: float = 90.0) -> dict[str, Route]:
    """构造三条参考路线：直线、S 弯、复合（直行 + 转弯 + 回折）。"""
    直线 = np.stack([np.linspace(0.0, length, 260), np.zeros(260)], axis=1)

    s = np.linspace(0.0, length, 260)
    s_弯 = np.stack(
        [s, 18.0 * np.sin(2.0 * math.pi * s / (2.2 * curve_radius))], axis=1
    )

    复合 = _integrate_path(
        segments=(
            (80.0, 0.0),
            (60.0, 1.0 / curve_radius),
            (50.0, 0.0),
            (60.0, -1.0 / curve_radius),
            (40.0, 0.0),
        ),
        step=0.5,
    )

    return {
        "straight": Route(waypoints=直线, name="直线路线"),
        "s_curve": Route(waypoints=s_弯, name="S 弯路线"),
        "composite": Route(waypoints=复合, name="复合路线（直行 + 左/右转）"),
    }
def build_obstacles(
    route: "Route",
    spacing: float,
    lateral_offset: float,
    pole_radius: float,
    pole_height: float,
    wall_margin: float,
    wall_height: float,
) -> ObstacleField:
    """沿路线生成电线杆，并在路线两侧远处放置围墙（提供水平强约束）。"""
    waypoints = route.waypoints
    poles: list[tuple[float, float, float, float]] = []
    accumulated = 0.0
    next_mark = 0.0
    for i in range(1, waypoints.shape[0]):
        start, end = waypoints[i - 1], waypoints[i]
        seg = float(np.linalg.norm(end - start))
        if seg < 1e-9:
            continue
        direction = (end - start) / seg
        normal = np.array([-direction[1], direction[0]])
        while accumulated + seg >= next_mark:
            ratio = (next_mark - accumulated) / seg
            centre = start + (end - start) * ratio
            for sign in (+1.0, -1.0):
                offset = centre + sign * lateral_offset * normal
                poles.append((float(offset[0]), float(offset[1]), pole_radius, pole_height))
            next_mark += spacing
        accumulated += seg

    y_min = float(waypoints[:, 1].min())
    y_max = float(waypoints[:, 1].max())
    walls = ((y_min - wall_margin, wall_height), (y_max + wall_margin, wall_height))
    return ObstacleField(poles=tuple(poles), walls=tuple(walls))
