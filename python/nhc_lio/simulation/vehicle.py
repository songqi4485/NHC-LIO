# -*- coding: utf-8 -*-
"""高保真车辆动力学模型（无 Gazebo 环境下的物理替代，见 DECISION_LOG D-002）。

模型组成：
    1. **平面动力学**：动态自行车模型（前/后轴侧偏角 + Pacejka 魔术公式侧向力），
       可产生真实侧滑（低附着转弯时 vy 显著非零）；
    2. **纵向动力学**：驱动/制动/滚阻/风阻，摩擦圆限制（|F| ≤ μFz）；
    3. **垂向动力学**：车身升沉 + 俯仰两自由度，前后悬架弹簧-阻尼由地形高程激励，
       坡道、减速带、起伏路面会产生真实垂向速度；
    4. **侧倾**：由侧向加速度驱动的一阶响应（quasi-static + 时间常数）。

所有参数通过 :class:`VehicleParams` 显式传入（无隐藏默认值）；积分采用半隐式欧拉，
步长由调用方（场景配置 / main）给出，建议 ≤ 2 ms。

坐标与符号约定：
    - 世界系：x 东、y 北、z 天；载体系：x 前、y 左、z 上（与 KITTI OXTS、LIO-SAM 一致）；
    - ``yaw`` 绕 z 轴逆时针为正；``pitch`` 抬头为正；``roll`` 左倾为正；
    - 侧偏角 ``alpha = atan2(vy + a*r, |vx|) - delta``（前轴）、``atan2(vy - b*r, |vx|)``（后轴）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..geometry.se3 import rpy_to_rot
from .terrain import TerrainField

重力加速度 = 9.80665


@dataclass(frozen=True)
class VehicleParams:
    """车辆参数（全部显式给定）。"""

    mass: float                 # kg
    inertia_z: float            # kg·m²（偏航）
    inertia_y: float            # kg·m²（俯仰）
    wheelbase_front: float      # m（质心 → 前轴）
    wheelbase_rear: float       # m（质心 → 后轴）
    track_width: float          # m
    cg_height: float            # m
    max_drive_force: float      # N
    max_brake_force: float      # N
    rolling_resistance: float   # N·s/m（线性滚阻）
    drag_coefficient: float     # N·s²/m²（风阻）
    tire_stiffness_b: float     # Pacejka B（1/rad）
    tire_shape_c: float         # Pacejka C
    suspension_stiffness_front: float  # N/m
    suspension_stiffness_rear: float   # N/m
    suspension_damping_front: float    # N·s/m
    suspension_damping_rear: float     # N·s/m
    roll_time_constant: float   # s（侧倾一阶响应）
    roll_gain: float            # rad per (m/s²)
    steering_max: float         # rad
    nominal_speed: float        # m/s（用于低速数值保护）

    @property
    def wheelbase(self) -> float:
        return self.wheelbase_front + self.wheelbase_rear


@dataclass(frozen=True)
class VehicleState:
    """车辆状态（平面 6 + 垂向 4 + 侧倾 2）。"""

    x: float
    y: float
    yaw: float
    vx: float
    vy: float
    yaw_rate: float
    z: float
    vz: float
    pitch: float
    pitch_rate: float
    roll: float
    roll_rate: float

    def as_array(self) -> np.ndarray:
        return np.array(
            [
                self.x, self.y, self.yaw, self.vx, self.vy, self.yaw_rate,
                self.z, self.vz, self.pitch, self.pitch_rate, self.roll, self.roll_rate,
            ],
            dtype=float,
        )


@dataclass(frozen=True)
class Control:
    """控制量：油门 0~1、制动 0~1、前轮转角 rad。"""

    throttle: float
    brake: float
    steering: float


@dataclass(frozen=True)
class Telemetry:
    """一个积分步的诊断量，用于 IMU 合成与质量检查。"""

    accel_body: tuple[float, float, float]
    gyro_body: tuple[float, float, float]
    speed: float
    speed_world: tuple[float, float, float]
    slip_angle_front: float
    slip_angle_rear: float
    normal_force_front: float
    normal_force_rear: float
    lateral_force_front: float
    lateral_force_rear: float
    friction_front: float
    friction_rear: float
    height_front: float
    height_rear: float
    vertical_accel: float


def _pacejka(alpha: np.ndarray | float, b: float, c: float) -> np.ndarray:
    """Pacejka 简化式 ``sin(C·atan(B·α))``（归一化到 [-1,1]）。"""
    a = np.asarray(alpha, dtype=float)
    return np.sin(c * np.arctan(b * a))


def step(
    state: VehicleState,
    control: Control,
    terrain: TerrainField,
    params: VehicleParams,
    dt: float,
) -> tuple[VehicleState, Telemetry]:
    """推进一个物理步长，返回新状态与诊断量。"""
    if dt <= 0.0:
        raise ValueError(f"步长必须为正，实际为 {dt}")

    a_ = params.wheelbase_front
    b_ = params.wheelbase_rear
    L = params.wheelbase

    cos_yaw, sin_yaw = math.cos(state.yaw), math.sin(state.yaw)
    前轴位置 = np.array([state.x + a_ * cos_yaw, state.y + a_ * sin_yaw])
    后轴位置 = np.array([state.x - b_ * cos_yaw, state.y - b_ * sin_yaw])

    h_f = float(terrain.height(np.array([前轴位置[0]]), np.array([前轴位置[1]]))[0])
    h_r = float(terrain.height(np.array([后轴位置[0]]), np.array([后轴位置[1]]))[0])
    mu_f = float(terrain.friction(np.array([前轴位置[0]]), np.array([前轴位置[1]]))[0])
    mu_r = float(terrain.friction(np.array([后轴位置[0]]), np.array([后轴位置[1]]))[0])

    # ---- 垂向：悬架激励 ----
    # 车身升沉 z 定义为「相对静态平衡的偏差」，因此压缩量必须用**相对高程差**
    # （前/后轴地形高程 − 质心处地形高程），否则坡道上会出现巨大的常值压缩量，
    # 导致车身被“顶起”到与地形高程同量级的错误状态。
    h_cg = float(terrain.height(np.array([state.x]), np.array([state.y]))[0])
    # 地形基准俯仰（前/后轴高差决定），车身俯仰以它为基准做「相对俯仰」，
    # 否则坡道上会残留恒定俯仰偏差并因 a≠b 产生虚假的净垂向力（导致升沉缓慢漂移）。
    基准俯仰 = math.atan2(h_f - h_r, L)
    相对俯仰 = state.pitch - 基准俯仰
    车身前安装点 = state.z + a_ * math.sin(相对俯仰)
    车身后安装点 = state.z - b_ * math.sin(相对俯仰)
    前压缩 = (h_f - h_cg) - 基准俯仰 * a_ - 车身前安装点
    后压缩 = (h_r - h_cg) + 基准俯仰 * b_ - 车身后安装点

    gx_f, gy_f = terrain.gradient(np.array([前轴位置[0]]), np.array([前轴位置[1]]))
    gx_r, gy_r = terrain.gradient(np.array([后轴位置[0]]), np.array([后轴位置[1]]))
    gx_cg, gy_cg = terrain.gradient(np.array([state.x]), np.array([state.y]))
    vx_world = state.vx * cos_yaw - state.vy * sin_yaw
    vy_world = state.vx * sin_yaw + state.vy * cos_yaw
    # 悬架激励率取「轴处相对高程」的变化率：dh/dt[(h_f - h_cg)]，
    # 这样恒定坡度下车身随地形整体抬升不产生虚假阻尼力（否则升沉会持续漂移）。
    dh_f = (float(gx_f[0]) - float(gx_cg[0])) * vx_world + (
        float(gy_f[0]) - float(gy_cg[0])
    ) * vy_world
    dh_r = (float(gx_r[0]) - float(gx_cg[0])) * vx_world + (
        float(gy_r[0]) - float(gy_cg[0])
    ) * vy_world

    前悬架力 = params.suspension_stiffness_front * 前压缩 + params.suspension_damping_front * (
        dh_f - (state.vz + a_ * state.pitch_rate)
    )
    后悬架力 = params.suspension_stiffness_rear * 后压缩 + params.suspension_damping_rear * (
        dh_r - (state.vz - b_ * state.pitch_rate)
    )

    z_ddot = (前悬架力 + 后悬架力) / params.mass
    pitch_ddot = (a_ * 前悬架力 - b_ * 后悬架力) / params.inertia_y

    # ---- 纵向：驱动 / 制动 / 阻力 ----
    驱动力 = max(0.0, min(1.0, control.throttle)) * params.max_drive_force
    制动力 = max(0.0, min(1.0, control.brake)) * params.max_brake_force
    滚阻 = params.rolling_resistance * state.vx
    风阻 = params.drag_coefficient * state.vx * abs(state.vx)
    纵向合力 = 驱动力 - (制动力 if state.vx > 0.0 else 0.0) - 滚阻 - 风阻

    # ---- 侧向：侧偏角 + Pacejka + 摩擦圆 ----
    vx_eff = max(abs(state.vx), 0.5 * params.nominal_speed)
    alpha_f = math.atan2(state.vy + a_ * state.yaw_rate, vx_eff) - control.steering
    alpha_r = math.atan2(state.vy - b_ * state.yaw_rate, vx_eff)

    # 纵向载荷转移（加速时前轴减载）
    ax_est = 纵向合力 / params.mass
    Fz_f = max(0.0, params.mass * 重力加速度 * b_ / L - params.mass * ax_est * params.cg_height / L)
    Fz_r = max(0.0, params.mass * 重力加速度 * a_ / L + params.mass * ax_est * params.cg_height / L)

    # 侧偏角按 SAE 定义（α = 前轮侧偏角），轮胎侧向力与 α 反号：
    #   Fy = -μFz·sin(C·atan(B·α))，使得「正转角 δ>0（左转）→ α<0 → Fy>0（向左）」
    Fy_f = -mu_f * Fz_f * float(_pacejka(alpha_f, params.tire_stiffness_b, params.tire_shape_c))
    Fy_r = -mu_r * Fz_r * float(_pacejka(alpha_r, params.tire_stiffness_b, params.tire_shape_c))

    # 摩擦圆：驱动力分配在后轴（后驱），后轴剩余侧向能力受限
    后轴纵向 = 0.5 * 纵向合力
    后轴极限 = mu_r * Fz_r
    if abs(后轴纵向) > 1e-9 and abs(Fy_r) > 1e-9:
        比例 = min(1.0, 后轴极限 / math.hypot(后轴纵向, Fy_r))
        Fy_r *= 比例
    前轴极限 = mu_f * Fz_f
    Fy_f = max(-前轴极限, min(前轴极限, Fy_f))

    # ---- 平面积分 ----
    ax = (纵向合力 - Fy_f * math.sin(control.steering)) / params.mass + state.yaw_rate * state.vy
    ay = (Fy_f * math.cos(control.steering) + Fy_r) / params.mass - state.yaw_rate * state.vx
    yaw_ddot = (
        a_ * Fy_f * math.cos(control.steering) - b_ * Fy_r
    ) / params.inertia_z

    vx_new = state.vx + ax * dt
    vy_new = state.vy + ay * dt
    yaw_rate_new = state.yaw_rate + yaw_ddot * dt
    yaw_new = state.yaw + yaw_rate_new * dt

    vx_world_new = vx_new * math.cos(yaw_new) - vy_new * math.sin(yaw_new)
    vy_world_new = vx_new * math.sin(yaw_new) + vy_new * math.cos(yaw_new)
    x_new = state.x + vx_world_new * dt
    y_new = state.y + vy_world_new * dt

    # ---- 垂向与侧倾积分 ----
    vz_new = state.vz + z_ddot * dt
    z_new = state.z + vz_new * dt
    pitch_rate_new = state.pitch_rate + pitch_ddot * dt
    pitch_new = state.pitch + pitch_rate_new * dt

    roll_target = max(
        -0.35, min(0.35, params.roll_gain * ay)
    )
    roll_rate_new = (roll_target - state.roll) / max(params.roll_time_constant, 1e-3)
    roll_new = state.roll + roll_rate_new * dt

    new_state = VehicleState(
        x=x_new, y=y_new, yaw=yaw_new,
        vx=vx_new, vy=vy_new, yaw_rate=yaw_rate_new,
        z=z_new, vz=vz_new, pitch=pitch_new, pitch_rate=pitch_rate_new,
        roll=roll_new, roll_rate=roll_rate_new,
    )

    # ---- 统一 3D 运动学与 IMU 合成量 ----
    # 绝对高程 z_abs = h(x,y) + z，故世界系垂向速度必须包含地形坡度贡献 dh/dt + vz
    vz_world_prev = float(gx_cg[0]) * vx_world + float(gy_cg[0]) * vy_world + state.vz
    gx_new, gy_new = terrain.gradient(np.array([x_new]), np.array([y_new]))
    vz_world_new = float(gx_new[0]) * vx_world_new + float(gy_new[0]) * vy_world_new + vz_new

    v_world_prev = np.array([vx_world, vy_world, vz_world_prev], dtype=float)
    v_world_new = np.array([vx_world_new, vy_world_new, vz_world_new], dtype=float)
    a_world = (v_world_new - v_world_prev) / dt

    # 右手系 FLU（x 前、y 左、z 上）ZYX 欧拉角：绕 +y 左轴正转对应低头，故 pitch_zyx = -state.pitch
    pitch_zyx = -pitch_new
    pitch_rate_zyx = -pitch_rate_new
    rot_body_to_world = rpy_to_rot(roll_new, pitch_zyx, yaw_new)
    specific_force = rot_body_to_world.T @ (a_world + np.array([0.0, 0.0, 重力加速度]))

    # 欧拉角导数 → 刚体载体系角速度 ω_B = vee(R^T R_dot)
    sr, cr = math.sin(roll_new), math.cos(roll_new)
    sp, cp = math.sin(pitch_zyx), math.cos(pitch_zyx)
    omega_x = roll_rate_new - sp * yaw_rate_new
    omega_y = cr * pitch_rate_zyx + sr * cp * yaw_rate_new
    omega_z = -sr * pitch_rate_zyx + cr * cp * yaw_rate_new

    telemetry = Telemetry(
        accel_body=(float(specific_force[0]), float(specific_force[1]), float(specific_force[2])),
        gyro_body=(float(omega_x), float(omega_y), float(omega_z)),
        speed=float(np.linalg.norm(v_world_new)),
        speed_world=(float(vx_world_new), float(vy_world_new), float(vz_world_new)),
        slip_angle_front=float(alpha_f),
        slip_angle_rear=float(alpha_r),
        normal_force_front=float(Fz_f),
        normal_force_rear=float(Fz_r),
        lateral_force_front=float(Fy_f),
        lateral_force_rear=float(Fy_r),
        friction_front=float(mu_f),
        friction_rear=float(mu_r),
        height_front=h_f,
        height_rear=h_r,
        vertical_accel=float(z_ddot),
    )
    return new_state, telemetry


def curvature_steering(speed: float, curvature: float, params: VehicleParams) -> float:
    """由期望曲率与车速计算稳态前轮转角（用于路线跟踪的前馈项）。"""
    if abs(speed) < 1e-6:
        return 0.0
    delta = math.atan(params.wheelbase * curvature)
    return max(-params.steering_max, min(params.steering_max, delta))
