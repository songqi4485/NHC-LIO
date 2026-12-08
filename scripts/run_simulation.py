#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""多地形仿真数据采集入口（阶段 3）。

用法：
    python scripts/run_simulation.py
    python scripts/run_simulation.py --terrains flat,slope --duration 6

纪律：
    1. 所有仿真参数在 ``main()`` 中显式设置，模块内不保留可调默认值；
    2. 输出原始数据到 ``data/raw/simulation/``（已被 .gitignore 排除），
       便于后续统一数据接口读取；
    3. 终端输出全中文，并打印速度/标签统计以证明「真实侧滑与垂向动态」。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

项目根 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(项目根 / "python"))

from nhc_lio.simulation.runner import run_scenario, save_result  # noqa: E402
from nhc_lio.simulation.scenarios import (  # noqa: E402
    ControllerParams,
    ScenarioConfig,
    build_obstacles,
    build_routes,
    build_terrain_catalog,
)
from nhc_lio.simulation.sensors import ImuParams, LidarParams, SensorMount  # noqa: E402
from nhc_lio.simulation.vehicle import VehicleParams  # noqa: E402


def main() -> int:
    # ===================== 仿真总配置（唯一参数源） =====================
    场景列表 = ["flat", "slope", "cross_slope", "speed_bump", "rough", "low_friction"]
    路线表 = {
        "flat": "straight",
        "slope": "straight",
        "cross_slope": "s_curve",
        "speed_bump": "straight",
        "rough": "s_curve",
        "low_friction": "s_curve",
    }
    仿真时长 = 12.0            # s
    初始速度 = 8.0             # m/s
    积分步长 = 0.002           # s
    随机种子 = 20261208
    输出根目录 = 项目根 / "data" / "raw" / "simulation"
    点云抽样间隔 = 1           # 保存全部点云帧（10 Hz），使关键帧间隔 τ=0.1 s 与论文 1 m 阈值匹配
    障碍物 = {
        "杆间距_m": 12.0,
        "杆侧向偏移_m": 7.0,
        "杆半径_m": 0.25,
        "杆高度_m": 4.5,
        "围墙余量_m": 12.0,
        "围墙高度_m": 6.0,
    }

    lidar_params = LidarParams(
        n_scans=64,
        horizontal_fov_deg=360.0,
        vertical_min_deg=-24.8,
        vertical_max_deg=2.0,
        horizontal_samples=360,
        scan_rate_hz=10.0,
        range_min=1.0,
        range_max=60.0,
        range_noise_std=0.02,
        dropout_prob=0.02,
        beam_step=1.0,
        refine_iterations=8,
    )
    imu_params = ImuParams(
        rate_hz=200.0,
        accel_noise=0.0028,
        gyro_noise=0.00016,
        accel_bias_init=(0.02, -0.03, 0.05),
        gyro_bias_init=(0.0004, -0.0003, 0.0006),
        accel_bias_walk=2.0e-5,
        gyro_bias_walk=2.0e-6,
        accel_range=160.0,
        gyro_range=34.0,
    )
    vehicle_params = VehicleParams(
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
    controller_params = ControllerParams(
        lookahead=8.0,
        max_lateral_accel=2.2,
        max_speed=13.0,
        min_speed=3.0,
        speed_kp=0.9,
        throttle_gain=1.2,
        brake_gain=1.0,
        wheelbase=vehicle_params.wheelbase,
    )
    sensor_mount = SensorMount(offset_xyz=(0.0, 0.0, 1.75), time_offset=0.0)
    # ===================================================================

    parser = argparse.ArgumentParser(description="NHC-LIO 多地形仿真数据采集")
    parser.add_argument("--terrains", default=",".join(场景列表), help="地形列表（逗号分隔）")
    parser.add_argument("--duration", type=float, default=仿真时长, help="每条序列时长（s）")
    parser.add_argument("--seed", type=int, default=随机种子, help="随机种子")
    parser.add_argument("--output", type=Path, default=输出根目录, help="输出根目录")
    args = parser.parse_args()

    地形目录 = build_terrain_catalog()
    路线目录 = build_routes()

    时间戳 = datetime.now().strftime("%Y%m%d_%H%M%S")
    输出目录 = (args.output if args.output.is_absolute() else 项目根 / args.output) / f"sim_{时间戳}"
    输出目录.mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    print("NHC-LIO 多地形物理仿真数据采集")
    print("=" * 74)
    print(f"输出目录      : {输出目录}")
    print(f"地形数量      : {len(args.terrains.split(','))}")
    print(f"每条序列时长  : {args.duration:.1f} s")
    print(f"积分步长      : {积分步长 * 1000:.1f} ms")
    print(f"IMU 频率      : {imu_params.rate_hz:.0f} Hz")
    print(f"LiDAR 频率    : {lidar_params.scan_rate_hz:.0f} Hz，{lidar_params.n_scans} 线，"
          f"{lidar_params.horizontal_samples} 列，量程 {lidar_params.range_max:.0f} m")
    print(f"随机种子      : {args.seed}")
    print("-" * 74)

    摘要: list[dict] = []
    总开始 = time.perf_counter()
    for index, terrain_key in enumerate([t.strip() for t in args.terrains.split(",") if t.strip()]):
        if terrain_key not in 地形目录.fields:
            print(f"跳过未知地形：{terrain_key}")
            continue
        路线名 = 路线表.get(terrain_key, "straight")
        scenario = ScenarioConfig(
            sequence_id=f"SIM-{terrain_key}-{args.seed}",
            terrain_key=terrain_key,
            route=路线目录[路线名],
            duration=args.duration,
            initial_speed=初始速度,
            dt=积分步长,
            seed=args.seed + index,
            vehicle=vehicle_params,
            controller=controller_params,
            imu=imu_params,
            lidar=lidar_params,
            sensor_mount=sensor_mount,
            lidar_subsample=点云抽样间隔,
        )
        print(f"[{index + 1}/{len(args.terrains.split(','))}] 地形：{terrain_key}（{地形目录.fields[terrain_key].description}）")
        场地 = replace(
            地形目录.fields[terrain_key],
            obstacles=build_obstacles(
                路线目录[路线名],
                障碍物["杆间距_m"],
                障碍物["杆侧向偏移_m"],
                障碍物["杆半径_m"],
                障碍物["杆高度_m"],
                障碍物["围墙余量_m"],
                障碍物["围墙高度_m"],
            ),
        )
        result = run_scenario(scenario, 场地, verbose=True, progress_every=4.0)
        序列目录 = save_result(result, 输出目录)

        v_lat = result.truth["v_lat"]
        v_up = result.truth["v_up"]
        speed = result.truth["speed"]
        摘要.append(
            {
                "sequence_id": result.sequence_id,
                "terrain_key": terrain_key,
                "route": 路线名,
                "duration_s": args.duration,
                "samples_imu": int(result.imu["time"].size),
                "frames_lidar": int(len(result.lidar_frames)),
                "speed_mean_mps": float(speed.mean()),
                "speed_max_mps": float(speed.max()),
                "v_lat_rms_mps": float(np.sqrt(np.mean(v_lat**2))),
                "v_lat_max_mps": float(np.max(np.abs(v_lat))),
                "v_up_rms_mps": float(np.sqrt(np.mean(v_up**2))),
                "v_up_max_mps": float(np.max(np.abs(v_up))),
                "output_dir": str(序列目录),
            }
        )

    总耗时 = time.perf_counter() - 总开始
    (输出目录 / "采集摘要.json").write_text(
        json.dumps({"生成时间": 时间戳, "摘要": 摘要}, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("-" * 74)
    print(f"{'序列':<26}{'速度均值':>9}{'速度最大':>9}{'v_lat有效值':>12}{'v_lat最大':>10}{'v_up有效值':>11}{'v_up最大':>9}")
    for row in 摘要:
        print(
            f"{row['sequence_id']:<26}"
            f"{row['speed_mean_mps']:>9.2f}"
            f"{row['speed_max_mps']:>9.2f}"
            f"{row['v_lat_rms_mps']:>12.3f}"
            f"{row['v_lat_max_mps']:>10.3f}"
            f"{row['v_up_rms_mps']:>11.3f}"
            f"{row['v_up_max_mps']:>9.3f}"
        )
    print("-" * 74)
    print(f"总耗时        : {总耗时:.1f} s")
    print(f"输出目录      : {输出目录}")
    print("说明：以上为物理仿真数据（非 KITTI 真实数据），仅用于流程与算法验证。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
