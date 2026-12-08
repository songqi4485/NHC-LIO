# -*- coding: utf-8 -*-
"""传感器仿真：IMU（白噪声/零偏/随机游走/饱和）与机械式多线 LiDAR（ring + 逐点相对时间）。

设计要点（对应任务书阶段三「四、传感器」）：
    1. LiDAR 采用**光线步进 + 二分细化**与地形高程场求交，天然产生遮挡与斜坡回波；
    2. 每点带 ``ring``（线号）与 ``time``（相对帧首的秒偏移，按方位角线性映射），
       与 LIO-SAM ``imageProjection`` 的字段要求一致（字段名 ``ring``、``time``）；
    3. IMU 输出**原始测量**（含零偏与噪声）与**零偏真值**，便于后续做去偏置与零偏收敛分析；
    4. 所有参数由场景配置显式传入，模块内不设可调默认值。

坐标：传感器系 = 载体系（x 前、y 左、z 上），安装偏移由 ``SensorMount`` 显式给出。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..geometry.se3 import rpy_to_rot
from .terrain import TerrainField
from .vehicle import VehicleState

重力加速度 = 9.80665


@dataclass(frozen=True)
class SensorMount:
    """传感器安装位置（载体系，m）与时间偏移（s）。"""

    offset_xyz: tuple[float, float, float]
    time_offset: float


@dataclass(frozen=True)
class ImuParams:
    """IMU 参数（全部显式给定）。"""

    rate_hz: float
    accel_noise: float      # m/s²/√Hz 连续噪声密度 → 离散标准差 = noise*sqrt(rate)
    gyro_noise: float       # rad/s/√Hz
    accel_bias_init: tuple[float, float, float]
    gyro_bias_init: tuple[float, float, float]
    accel_bias_walk: float  # m/s³/√Hz
    gyro_bias_walk: float   # rad/s²/√Hz
    accel_range: float      # m/s²（饱和）
    gyro_range: float       # rad/s（饱和）


@dataclass(frozen=True)
class ImuSample:
    """单帧 IMU 测量。"""

    time: float
    accel: tuple[float, float, float]
    gyro: tuple[float, float, float]
    accel_bias: tuple[float, float, float]
    gyro_bias: tuple[float, float, float]
    accel_true: tuple[float, float, float]
    gyro_true: tuple[float, float, float]


class ImuSimulator:
    """IMU 仿真器（状态化：零偏随机游走）。"""

    def __init__(self, params: ImuParams, rng: np.random.Generator) -> None:
        self._p = params
        self._rng = rng
        self._accel_bias = np.array(params.accel_bias_init, dtype=float)
        self._gyro_bias = np.array(params.gyro_bias_init, dtype=float)
        self._last_time: float | None = None

    @property
    def period(self) -> float:
        return 1.0 / self._p.rate_hz

    def sample(
        self,
        time: float,
        accel_true: tuple[float, float, float],
        gyro_true: tuple[float, float, float],
    ) -> ImuSample:
        """按真实比力/角速度生成含噪测量（零偏按 √dt 随机游走）。"""
        if self._last_time is None:
            dt = self.period
        else:
            dt = max(time - self._last_time, 0.0)
        self._last_time = time

        self._accel_bias = self._accel_bias + self._rng.normal(0.0, 1.0, 3) * self._p.accel_bias_walk * math.sqrt(dt)
        self._gyro_bias = self._gyro_bias + self._rng.normal(0.0, 1.0, 3) * self._p.gyro_bias_walk * math.sqrt(dt)

        accel_sigma = self._p.accel_noise * math.sqrt(self._p.rate_hz)
        gyro_sigma = self._p.gyro_noise * math.sqrt(self._p.rate_hz)
        accel = np.array(accel_true, float) + self._accel_bias + self._rng.normal(0.0, accel_sigma, 3)
        gyro = np.array(gyro_true, float) + self._gyro_bias + self._rng.normal(0.0, gyro_sigma, 3)

        accel = np.clip(accel, -self._p.accel_range, self._p.accel_range)
        gyro = np.clip(gyro, -self._p.gyro_range, self._p.gyro_range)
        return ImuSample(
            time=time,
            accel=tuple(float(v) for v in accel),
            gyro=tuple(float(v) for v in gyro),
            accel_bias=tuple(float(v) for v in self._accel_bias),
            gyro_bias=tuple(float(v) for v in self._gyro_bias),
            accel_true=tuple(float(v) for v in accel_true),
            gyro_true=tuple(float(v) for v in gyro_true),
        )


@dataclass(frozen=True)
class LidarParams:
    """机械式多线 LiDAR 参数（尽量贴近 Velodyne HDL-64E）。"""

    n_scans: int
    horizontal_fov_deg: float
    vertical_min_deg: float
    vertical_max_deg: float
    horizontal_samples: int
    scan_rate_hz: float
    range_min: float
    range_max: float
    range_noise_std: float
    dropout_prob: float
    beam_step: float          # 光线步进长度（m），越小越精确越慢
    refine_iterations: int    # 二分细化次数


@dataclass(frozen=True)
class LidarFrame:
    """一帧点云（传感器系）。"""

    time: float
    points: np.ndarray       # (N,3) 传感器系 x,y,z
    ring: np.ndarray         # (N,) uint16
    rel_time: np.ndarray     # (N,) 相对帧首秒偏移
    intensity: np.ndarray    # (N,) 0~1
    points_world: np.ndarray  # (N,3) 世界系（真值，供建图评估）


def _rotation_from_state(state: VehicleState) -> np.ndarray:
    """由车辆姿态构造载体系→世界系旋转（标准右手系 FLU ZYX：pitch_zyx = -state.pitch）。"""
    return rpy_to_rot(state.roll, -state.pitch, state.yaw)


class LidarSimulator:
    """多线 LiDAR 仿真器：与地形场求交，输出 ring 与逐点相对时间。"""

    def __init__(self, params: LidarParams, mount: SensorMount, terrain: TerrainField) -> None:
        self._p = params
        self._mount = mount
        self._terrain = terrain

        垂直角 = np.deg2rad(
            np.linspace(params.vertical_min_deg, params.vertical_max_deg, params.n_scans)
        )
        self._elev = 垂直角
        fov = math.radians(params.horizontal_fov_deg)
        self._azimuth = np.linspace(0.0, fov, params.horizontal_samples, endpoint=False)
        az_grid, el_grid = np.meshgrid(self._azimuth, self._elev, indexing="ij")
        self._dir_body = np.stack(
            [
                np.cos(el_grid) * np.cos(az_grid),
                np.cos(el_grid) * np.sin(az_grid),
                np.sin(el_grid),
            ],
            axis=-1,
        ).reshape(-1, 3)
        self._ring_index = np.repeat(np.arange(params.n_scans), params.horizontal_samples).astype(np.uint16)
        self._az_flat = az_grid.reshape(-1)
        self._cos_incidence_hint = np.abs(np.sin(el_grid.reshape(-1)))

    @property
    def period(self) -> float:
        return 1.0 / self._p.scan_rate_hz

    def scan(self, state: VehicleState, time: float, rng: np.random.Generator) -> LidarFrame:
        """对当前位姿生成一帧点云（瞬时快照模型，rel_time 按方位角线性生成以兼容 LIO-SAM 接口）。"""
        rot = _rotation_from_state(state)
        ground_z = float(self._terrain.height(np.array([state.x]), np.array([state.y]))[0])
        origin = (
            np.array([state.x, state.y, ground_z + state.z], dtype=float)
            + rot @ np.array(self._mount.offset_xyz, dtype=float)
        )

        方向世界 = self._dir_body @ rot.T  # (N,3)

        距离 = np.full(方向世界.shape[0], np.inf)
        活跃 = np.ones(方向世界.shape[0], dtype=bool)
        t = np.full(方向世界.shape[0], self._p.range_min)

        # 粗步进：找首个「射线上方→下方」穿越点
        前高 = np.full_like(t, np.inf)
        while np.any(活跃) and np.any(t < self._p.range_max):
            t_act = t[活跃]
            pts = origin + 方向世界[活跃] * t_act[:, None]
            h = self._terrain.height(pts[:, 0], pts[:, 1])
            穿越 = pts[:, 2] <= h
            if self._terrain.obstacles is not None:
                穿越 |= self._terrain.obstacles.inside(pts[:, 0], pts[:, 1], pts[:, 2])
            idx_act = np.flatnonzero(活跃)
            if np.any(穿越):
                命中 = idx_act[穿越]
                距离[命中] = t[命中]
                活跃[命中] = False
            t[活跃] = t[活跃] + self._p.beam_step
            # 超出最大量程的射线停用
            越界 = t > self._p.range_max
            活跃 &= ~越界

        # 二分细化命中距离
        有效 = np.isfinite(距离)
        if np.any(有效):
            lo = np.maximum(距离[有效] - self._p.beam_step, self._p.range_min)
            hi = 距离[有效].copy()
            for _ in range(max(1, self._p.refine_iterations)):
                mid = 0.5 * (lo + hi)
                pts = origin + 方向世界[有效] * mid[:, None]
                h = self._terrain.height(pts[:, 0], pts[:, 1])
                hit = pts[:, 2] <= h
                if self._terrain.obstacles is not None:
                    hit |= self._terrain.obstacles.inside(pts[:, 0], pts[:, 1], pts[:, 2])
                above = ~hit
                lo = np.where(above, mid, lo)
                hi = np.where(above, hi, mid)
            距离[有效] = 0.5 * (lo + hi)

        # 射程与丢包筛选
        保留 = np.isfinite(距离) & (距离 >= self._p.range_min) & (距离 <= self._p.range_max)
        if self._p.dropout_prob > 0.0:
            保留 &= rng.random(距离.shape[0]) > self._p.dropout_prob

        距离_保留 = 距离[保留]
        距离_保留 = 距离_保留 + rng.normal(0.0, self._p.range_noise_std, 距离_保留.size)
        rel = 距离_保留 / max(self._p.range_max, 1e-6)  # 归一化距离，用于强度衰减
        强度 = np.clip(0.6 * self._cos_incidence_hint[保留] + 0.4 * np.exp(-3.0 * rel), 0.0, 1.0)

        # 传感器局部系点坐标必须使用局部方向 self._dir_body（而非世界方向 方向世界），
        # 再通过 points @ rot.T + origin 变换到世界系，杜绝二次旋转错误。
        points = self._dir_body[保留] * 距离_保留[:, None]
        # 强度叠加少量噪声
        强度 = np.clip(强度 + rng.normal(0.0, 0.01, 强度.size), 0.0, 1.0)

        # 逐点相对时间：按方位角线性映射到 [0, 扫描周期)
        az = self._az_flat[保留]
        点时间 = (az / (2.0 * math.pi)) * self.period

        顺序 = np.argsort(点时间, kind="stable")
        points = points[顺序]
        ring = self._ring_index[保留][顺序]
        rel_time = 点时间[顺序]
        intensity = 强度[顺序]
        world = points @ rot.T + origin

        return LidarFrame(
            time=time,
            points=points,
            ring=ring,
            rel_time=rel_time,
            intensity=intensity,
            points_world=world,
        )
