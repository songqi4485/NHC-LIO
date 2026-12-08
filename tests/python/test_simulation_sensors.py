# -*- coding: utf-8 -*-
"""传感器仿真与场景运行器测试（阶段 3）。

覆盖：
    1. LiDAR：字段合法性（ring 范围、点级时间单调且在扫描周期内、量程、强度）、非空点云；
    2. IMU：采样率、噪声量级、零偏随机游走有界；
    3. 运行器：IMU/真值长度一致、v_lat 与载体系 y 速度一致、元数据完整；
    4. 场景：地形目录 ≥ 8 类、路线曲率合理。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

项目根 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(项目根 / "python"))

from nhc_lio.simulation.runner import run_scenario  # noqa: E402
from nhc_lio.simulation.scenarios import (  # noqa: E402
    ControllerParams,
    Route,
    ScenarioConfig,
    build_routes,
    build_terrain_catalog,
)
from nhc_lio.simulation.sensors import ImuParams, ImuSimulator, LidarParams, LidarSimulator, SensorMount  # noqa: E402
from nhc_lio.simulation.vehicle import VehicleParams, VehicleState  # noqa: E402


def _lidar() -> LidarParams:
    return LidarParams(
        n_scans=16,
        horizontal_fov_deg=360.0,
        vertical_min_deg=-24.8,
        vertical_max_deg=2.0,
        horizontal_samples=80,
        scan_rate_hz=10.0,
        range_min=1.0,
        range_max=40.0,
        range_noise_std=0.01,
        dropout_prob=0.0,
        beam_step=1.5,
        refine_iterations=6,
    )


def _vehicle() -> VehicleParams:
    return VehicleParams(
        mass=1600.0, inertia_z=2400.0, inertia_y=900.0,
        wheelbase_front=1.25, wheelbase_rear=1.35, track_width=1.55, cg_height=0.55,
        max_drive_force=6500.0, max_brake_force=9000.0, rolling_resistance=22.0,
        drag_coefficient=0.42, tire_stiffness_b=9.0, tire_shape_c=1.35,
        suspension_stiffness_front=38000.0, suspension_stiffness_rear=42000.0,
        suspension_damping_front=4200.0, suspension_damping_rear=4600.0,
        roll_time_constant=0.25, roll_gain=0.02, steering_max=0.6, nominal_speed=1.0,
    )


def _imu(rate: float) -> ImuParams:
    return ImuParams(
        rate_hz=rate,
        accel_noise=0.0028,
        gyro_noise=0.00016,
        accel_bias_init=(0.02, -0.03, 0.05),
        gyro_bias_init=(0.0004, -0.0003, 0.0006),
        accel_bias_walk=2.0e-5,
        gyro_bias_walk=2.0e-6,
        accel_range=160.0,
        gyro_range=34.0,
    )


def test_地形目录覆盖八类() -> None:
    目录 = build_terrain_catalog()
    assert len(目录.fields) >= 8
    for key in ("flat", "slope", "cross_slope", "speed_bump", "rough", "irregular", "low_friction", "composite"):
        assert key in 目录.fields, f"缺少地形 {key}"


def test_路线曲率为有限值() -> None:
    routes = build_routes()
    for name, route in routes.items():
        assert route.waypoints.shape[1] == 2
        for i in range(1, route.waypoints.shape[0] - 1):
            κ = route.curvature(i)
            assert np.isfinite(κ)
            assert abs(κ) < 1.0, f"{name} 曲率异常 {κ}"


def test_激光雷达字段合法() -> None:
    地形 = build_terrain_catalog().get("flat")
    sim = LidarSimulator(_lidar(), SensorMount(offset_xyz=(0.0, 0.0, 1.75), time_offset=0.0), 地形)
    状态 = VehicleState(0, 0, 0, 8.0, 0, 0, 0, 0, 0, 0, 0, 0)
    frame = sim.scan(状态, time=0.0, rng=np.random.default_rng(7))

    assert frame.points.shape[0] > 100, "平坦地形点云过少"
    assert frame.ring.shape[0] == frame.points.shape[0]
    assert frame.ring.dtype == np.uint16
    assert frame.ring.max() < _lidar().n_scans
    assert frame.rel_time.min() >= 0.0
    assert frame.rel_time.max() < sim.period + 1e-9
    assert np.all(np.diff(frame.rel_time) >= -1e-9), "点级时间必须单调不减"
    ranges = np.linalg.norm(frame.points, axis=1)
    assert ranges.min() >= _lidar().range_min - 1e-6
    assert ranges.max() <= _lidar().range_max + 1e-6
    assert 0.0 <= frame.intensity.min() and frame.intensity.max() <= 1.0
    assert np.all(np.isfinite(frame.points))


def test_IMU采样率与噪声() -> None:
    仿真器 = ImuSimulator(_imu(200.0), np.random.default_rng(3))
    样本 = [仿真器.sample(i * 0.005, (0.0, 0.0, 9.80665), (0.0, 0.0, 0.05)) for i in range(400)]
    assert len(样本) == 400
    加速度 = np.array([s.accel for s in 样本])
    # 静止时 z 轴比力应≈g，噪声标准差约 0.0028*sqrt(200)≈0.04
    assert abs(加速度[:, 2].mean() - 9.80665) < 0.2
    assert 0.01 < 加速度[:, 2].std() < 0.12
    零偏 = np.array([s.accel_bias for s in 样本])
    assert np.all(np.abs(零偏) < 0.5), "零偏随机游走发散"


def test_运行器数据一致() -> None:
    地形 = build_terrain_catalog().get("speed_bump")
    场景 = ScenarioConfig(
        sequence_id="UT-001",
        terrain_key="speed_bump",
        route=build_routes()["straight"],
        duration=1.0,
        initial_speed=6.0,
        dt=0.002,
        seed=11,
        vehicle=_vehicle(),
        controller=ControllerParams(
            lookahead=8.0, max_lateral_accel=2.2, max_speed=10.0, min_speed=3.0,
            speed_kp=0.9, throttle_gain=1.2, brake_gain=1.0, wheelbase=2.6,
        ),
        imu=_imu(200.0),
        lidar=_lidar(),
        sensor_mount=SensorMount(offset_xyz=(0.0, 0.0, 1.75), time_offset=0.0),
        lidar_subsample=5,
    )
    结果 = run_scenario(场景, 地形, verbose=False, progress_every=10.0)

    assert 结果.truth["time"].size > 150
    assert 结果.imu["time"].size == 结果.truth["time"].size
    # IMU 采样必须落在严格均匀网格上（频率一致性），否则训练窗口时间语义会漂移
    间距 = np.diff(结果.imu["time"])
    assert np.allclose(间距, 1.0 / 200.0, atol=1e-9), f"IMU 采样非均匀：min={间距.min():.6f} max={间距.max():.6f}"
    assert np.all(np.diff(结果.truth["time"]) > 0), "真值时间必须严格递增"
    # v_lat / v_up 必须与载体系速度分量一致（由坐标变换得到，非人为置零）
    assert np.allclose(结果.truth["v_lat"], 结果.truth["velocity_body"][:, 1])
    assert np.allclose(结果.truth["v_up"], 结果.truth["velocity_body"][:, 2])
    assert 结果.truth["v_up"].std() > 1e-4, "减速带工况应有垂向速度变化"
    for key in ("sequence_id", "terrain_key", "seed", "imu_rate_hz", "lidar_scans", "vehicle"):
        assert key in 结果.meta
    assert len(结果.lidar_frames) >= 1


def test_激光雷达斜坡姿态坐标无双旋转且落于地形() -> None:
    """非零位姿/高程/斜坡下：points 为传感器局部系，points_world 严格命中地形表面。"""
    from nhc_lio.geometry.se3 import rpy_to_rot
    from nhc_lio.simulation.terrain import FrictionField, SlopeTerrain, TerrainField

    斜坡 = TerrainField(
        components=(SlopeTerrain(grade=0.10, heading_rad=0.0),),
        friction_field=FrictionField(nominal=0.9, patches=()),
        description="10% 解析斜坡",
    )
    无噪雷达 = LidarParams(
        n_scans=16, horizontal_fov_deg=360.0, vertical_min_deg=-24.8, vertical_max_deg=2.0,
        horizontal_samples=60, scan_rate_hz=10.0, range_min=1.0, range_max=40.0,
        range_noise_std=0.0, dropout_prob=0.0, beam_step=0.5, refine_iterations=10,
    )
    mount = SensorMount(offset_xyz=(0.0, 0.0, 1.75), time_offset=0.0)
    sim = LidarSimulator(无噪雷达, mount, 斜坡)
    状态 = VehicleState(
        x=30.0, y=5.0, yaw=0.7, vx=8.0, vy=0.0, yaw_rate=0.0,
        z=0.02, vz=0.0, pitch=0.10, pitch_rate=0.0, roll=0.05, roll_rate=0.0,
    )
    frame = sim.scan(状态, time=1.0, rng=np.random.default_rng(42))
    assert frame.points.shape[0] > 50

    rot = rpy_to_rot(状态.roll, -状态.pitch, 状态.yaw)
    ground_z = float(斜坡.height(np.array([状态.x]), np.array([状态.y]))[0])
    origin = np.array([状态.x, 状态.y, ground_z + 状态.z]) + rot @ np.array(mount.offset_xyz)

    # 传感器系点经一次外参旋转加平移必须精确等于 points_world
    reconstructed_world = frame.points @ rot.T + origin
    assert np.allclose(reconstructed_world, frame.points_world, atol=1e-9)

    # 世界系命中点必须严格落在斜坡表面（此前缺地形高程+双旋转会偏出数米）
    expected_h = 斜坡.height(frame.points_world[:, 0], frame.points_world[:, 1])
    assert float(np.max(np.abs(frame.points_world[:, 2] - expected_h))) < 1e-2


def test_仿真速度标签与位置导数及重力投影一致() -> None:
    """坡道/起伏地形下：R^T (dp/dt) 与 truth_velocity_body 一致，且比力含俯仰重力分量。"""
    from nhc_lio.geometry.se3 import rpy_to_rot, so3_exp

    坡道 = build_terrain_catalog().get("slope")
    场景 = ScenarioConfig(
        sequence_id="UT-SLOPE",
        terrain_key="slope",
        route=build_routes()["straight"],
        duration=2.0,
        initial_speed=8.0,
        dt=0.002,
        seed=19,
        vehicle=_vehicle(),
        controller=ControllerParams(
            lookahead=8.0, max_lateral_accel=2.2, max_speed=10.0, min_speed=3.0,
            speed_kp=0.9, throttle_gain=1.2, brake_gain=1.0, wheelbase=2.6,
        ),
        imu=_imu(200.0),
        lidar=_lidar(),
        sensor_mount=SensorMount(offset_xyz=(0.0, 0.0, 1.75), time_offset=0.0),
        lidar_subsample=10,
    )
    结果 = run_scenario(场景, 坡道, verbose=False, progress_every=10.0)

    t = 结果.truth["time"]
    pos = 结果.truth["position"]
    rpy = 结果.truth["rpy"]
    v_body = 结果.truth["velocity_body"]

    # 1) 位置中央差分旋入载体系必须与保存的 velocity_body 闭合
    dp_dt = np.gradient(pos, t, axis=0)
    v_body_from_pos = np.array([rpy_to_rot(*rpy[k]).T @ dp_dt[k] for k in range(len(t))])
    rms_err = np.sqrt(np.mean((v_body_from_pos[5:-5] - v_body[5:-5]) ** 2, axis=0))
    assert float(rms_err[1]) < 0.03 and float(rms_err[2]) < 0.03, f"速度与位置导数不一致：{rms_err}"

    # 2) 上坡段（pitch_zyx < 0）真实比力 x 分量必含 +g*sin(slope) 投影（> 0.3 m/s²）
    assert float(结果.imu["accel_true"][50:, 0].mean()) > 0.3

    # 3) 真实陀螺前向积分必须与保存的 truth_rpy 闭合
    rot = rpy_to_rot(*rpy[0])
    for k in range(1, len(t)):
        dt_k = float(t[k] - t[k - 1])
        rot = rot @ so3_exp(结果.imu["gyro_true"][k] * dt_k)
    rot_err = np.linalg.norm(rot.T @ rpy_to_rot(*rpy[-1]) - np.eye(3))
    assert float(rot_err) < 0.02, f"陀螺积分与真值姿态偏差过大：{rot_err}"
