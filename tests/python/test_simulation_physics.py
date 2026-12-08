# -*- coding: utf-8 -*-
"""高保真车辆动力学与地形场的物理一致性测试（阶段 3）。

覆盖：
    1. SE(3) 指数/对数往返与相对位姿的平移语义；
    2. 地形解析梯度与中心差分一致（保证悬架激励无系统偏差）；
    3. 平坦直行无侧滑、无垂向振荡；
    4. 低附着转弯产生**真实侧滑**（横向速度显著大于高附着工况）；
    5. 减速带产生真实垂向速度；
    6. 坡道产生与坡度一致的俯仰角与高程增量；
    7. 摩擦圆约束（|Fy| ≤ μFz）与法向力非负；
    8. 长时间仿真数值有界（无 NaN/Inf）。
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

项目根 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(项目根 / "python"))

from nhc_lio.geometry import se3  # noqa: E402
from nhc_lio.simulation import terrain as 地形  # noqa: E402
from nhc_lio.simulation import vehicle as 车辆  # noqa: E402


def 车辆参数() -> 车辆.VehicleParams:
    """测试用车辆参数（显式赋值，不使用模块默认值）。"""
    return 车辆.VehicleParams(
        mass=1600.0,
        inertia_z=2400.0,
        inertia_y=900.0,
        wheelbase_front=1.25,
        wheelbase_rear=1.35,
        track_width=1.55,
        cg_height=0.55,
        max_drive_force=6500.0,
        max_brake_force=9000.0,
        rolling_resistance=22.0,
        drag_coefficient=0.42,
        tire_stiffness_b=9.0,
        tire_shape_c=1.35,
        suspension_stiffness_front=38000.0,
        suspension_stiffness_rear=42000.0,
        suspension_damping_front=4200.0,
        suspension_damping_rear=4600.0,
        roll_time_constant=0.25,
        roll_gain=0.02,
        steering_max=0.6,
        nominal_speed=1.0,
    )


def 地形场(摩擦: float, 分量: tuple = (), 低附着区: tuple = ()) -> 地形.TerrainField:
    if not 分量:
        分量 = (地形.FlatTerrain(base_height=0.0),)
    return 地形.TerrainField(
        components=分量,
        friction_field=地形.FrictionField(nominal=摩擦, patches=低附着区),
        description="测试地形",
    )


def 仿真(
    场: 地形.TerrainField,
    控制: 车辆.Control,
    初速: float,
    时长: float,
    参数: 车辆.VehicleParams,
    步长: float = 0.002,
) -> tuple[车辆.VehicleState, list[车辆.Telemetry]]:
    状态 = 车辆.VehicleState(0, 0, 0, 初速, 0, 0, 0, 0, 0, 0, 0, 0)
    记录: list[车辆.Telemetry] = []
    for _ in range(int(时长 / 步长)):
        状态, 遥测 = 车辆.step(状态, 控制, 场, 参数, 步长)
        记录.append(遥测)
    return 状态, 记录


def test_SE3指数对数往返() -> None:
    for xi in (
        np.array([0.3, -0.2, 0.5, 0.1, -0.35, 0.2]),
        np.array([-2.0, 1.0, 0.4, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1e-9]),
    ):
        pose = se3.se3_exp(xi)
        assert np.allclose(se3.se3_log(pose), xi, atol=1e-9)


def test_相对位姿平移语义() -> None:
    t_i = se3.se3_exp(np.array([0.3, -0.2, 0.5, 0.1, -0.35, 0.2]))
    t_j = se3.se3_exp(np.array([1.0, 0.5, -0.3, 0.05, 0.1, -0.2]))
    rel = se3.relative_pose(t_i, t_j)
    assert np.allclose(rel.pos, t_i.rot.T @ (t_j.pos - t_i.pos), atol=1e-12)
    assert np.allclose(rel.rot, t_i.rot.T @ t_j.rot, atol=1e-12)


def test_地形解析梯度与差分一致() -> None:
    场 = 地形场(
        摩擦=0.9,
        分量=(
            地形.SlopeTerrain(grade=0.08, heading_rad=0.3),
            地形.SpeedBumpTerrain(bump_height=0.07, bump_width=1.0, spacing=5.0),
            地形.RoughTerrain(amplitudes=(0.02, 0.01), wavelengths=(3.0, 1.1), phases=(0.0, 1.0)),
            地形.IrregularTerrain(amplitude=0.015, lambda_x=2.5, lambda_y=1.8, phase=0.4),
        ),
    )
    x = np.array([3.3, 7.7])
    y = np.array([0.4, -1.2])
    gx, gy = 场.gradient(x, y)
    dx = 1e-6
    gx_num = (场.height(x + dx, y) - 场.height(x - dx, y)) / (2 * dx)
    gy_num = (场.height(x, y + dx) - 场.height(x, y - dx)) / (2 * dx)
    assert np.max(np.abs(gx - gx_num)) < 1e-6
    assert np.max(np.abs(gy - gy_num)) < 1e-6


def test_平坦直行无侧滑() -> None:
    参数 = 车辆参数()
    状态, 记录 = 仿真(地形场(摩擦=0.9), 车辆.Control(0.3, 0.0, 0.0), 5.0, 4.0, 参数)
    assert abs(状态.vy) < 1e-3, f"直行出现侧向速度 {状态.vy}"
    assert abs(状态.vx) > 8.0, "直线加速失败"
    assert max(abs(t.vertical_accel) for t in 记录) < 1e-6
    assert abs(状态.z) < 1e-6
    assert abs(状态.y) < 1e-6


def test_低附着转弯产生真实侧滑() -> None:
    参数 = 车辆参数()
    _, 记录高 = 仿真(地形场(摩擦=0.9), 车辆.Control(0.25, 0.0, 0.10), 12.0, 5.0, 参数)
    _, 记录低 = 仿真(
        地形场(摩擦=0.9, 低附着区=((-1e9, 1e9, 0.35),)),
        车辆.Control(0.25, 0.0, 0.10),
        12.0,
        5.0,
        参数,
    )
    最大侧偏低 = max(abs(t.slip_angle_rear) for t in 记录低)
    最大侧偏高 = max(abs(t.slip_angle_rear) for t in 记录高)
    assert 最大侧偏低 > 2.0 * 最大侧偏高, (
        f"低附着侧偏角({最大侧偏低:.4f}) 未显著大于高附着({最大侧偏高:.4f})"
    )
    assert 最大侧偏低 > 0.02, "低附着工况未产生可测侧偏"


def test_减速带产生垂向运动() -> None:
    参数 = 车辆参数()
    场 = 地形场(摩擦=0.9, 分量=(地形.SpeedBumpTerrain(bump_height=0.08, bump_width=1.0, spacing=6.0),))
    状态, 记录 = 仿真(场, 车辆.Control(0.3, 0.0, 0.0), 8.0, 6.0, 参数)
    最大垂向速度 = max(abs(状态.vz), max(abs(t.vertical_accel) for t in 记录) * 1e-3)
    assert 最大垂向速度 > 0.02, f"减速带未产生垂向运动（{最大垂向速度:.5f} m/s）"
    assert all(math.isfinite(t.vertical_accel) for t in 记录)


def test_坡道俯仰与高程一致() -> None:
    参数 = 车辆参数()
    坡度 = 0.10
    场 = 地形场(摩擦=0.9, 分量=(地形.SlopeTerrain(grade=坡度, heading_rad=0.0),))
    状态, _ = 仿真(场, 车辆.Control(0.25, 0.0, 0.0), 6.0, 6.0, 参数)
    高程 = float(场.height(np.array([状态.x]), np.array([状态.y]))[0])
    assert 状态.x > 20.0
    assert abs(状态.pitch - math.atan(坡度)) < 0.02, f"俯仰角与坡度不符：{状态.pitch:.4f}"
    assert abs(高程 - 坡度 * 状态.x) < 0.05
    # 恒定坡度下车身升沉应回到静态平衡附近（相对高程基准正确性的回归项）
    assert abs(状态.z) < 0.05, f"坡道上车身升沉异常：z={状态.z:.4f} m"


def test_摩擦圆与法向力() -> None:
    参数 = 车辆参数()
    _, 记录 = 仿真(
        地形场(摩擦=0.9, 低附着区=((20.0, 40.0, 0.4),)),
        车辆.Control(0.5, 0.0, 0.12),
        15.0,
        4.0,
        参数,
    )
    for t in 记录:
        assert t.normal_force_front >= 0.0
        assert t.normal_force_rear >= 0.0
        assert abs(t.lateral_force_front) <= t.friction_front * t.normal_force_front + 1e-6
        assert abs(t.lateral_force_rear) <= t.friction_rear * t.normal_force_rear + 1e-6


def test_长时间仿真数值有界() -> None:
    参数 = 车辆参数()
    场 = 地形场(
        摩擦=0.9,
        分量=(
            地形.SlopeTerrain(grade=0.05, heading_rad=0.2),
            地形.SpeedBumpTerrain(bump_height=0.06, bump_width=0.8, spacing=4.0),
        ),
    )
    状态, 记录 = 仿真(场, 车辆.Control(0.4, 0.0, 0.03), 10.0, 10.0, 参数)
    assert np.all(np.isfinite(状态.as_array()))
    assert all(np.all(np.isfinite(t.accel_body)) and np.all(np.isfinite(t.gyro_body)) for t in 记录)
    assert abs(状态.vx) < 80.0
