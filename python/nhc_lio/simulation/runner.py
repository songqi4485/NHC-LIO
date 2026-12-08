# -*- coding: utf-8 -*-
"""仿真运行器：按场景推进物理循环，合成 IMU / LiDAR，记录真值与标签。

输出结构（每条序列一个目录）：
    ``<输出目录>/<sequence_id>/sim.npz``  —— IMU、真值位姿速度、点云（按需抽样）
    ``<输出目录>/<sequence_id>/meta.json`` —— 序列元数据（地形、种子、版本、参数摘要）
    ``<输出目录>/<sequence_id>/轨迹.csv``  —— 世界系位姿与车体系速度（便于快速检查）

标签定义（论文要求）：
    ``v_lat = (R^T v_world)_y``、``v_up = (R^T v_world)_z``（载体系 y 左、z 上），
    **由坐标变换得到，不做任何人为置零**。
"""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .scenarios import ScenarioConfig, track_control
from .sensors import ImuSample, ImuSimulator, LidarSimulator
from .terrain import TerrainField
from .vehicle import VehicleState, step


@dataclass(frozen=True)
class SimulationResult:
    """一次仿真运行的完整记录。"""

    sequence_id: str
    meta: dict
    imu: dict[str, np.ndarray]
    truth: dict[str, np.ndarray]
    lidar_times: np.ndarray
    lidar_frames: list[dict]


def _rot_from_state(state: VehicleState) -> np.ndarray:
    cr, sr = math.cos(state.roll), math.sin(state.roll)
    cp, sp = math.cos(state.pitch), math.sin(state.pitch)
    cy, sy = math.cos(state.yaw), math.sin(state.yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def run_scenario(
    scenario: ScenarioConfig,
    terrain: TerrainField,
    verbose: bool = True,
    progress_every: float = 2.0,
) -> SimulationResult:
    """执行一条仿真序列。"""
    rng = np.random.default_rng(scenario.seed)
    imu_sim = ImuSimulator(scenario.imu, rng)
    lidar_sim = LidarSimulator(scenario.lidar, scenario.sensor_mount, terrain)

    起点 = scenario.route.point_at(0)
    次点 = scenario.route.point_at(1)
    初始朝向 = math.atan2(float(次点[1] - 起点[1]), float(次点[0] - 起点[0]))
    state = VehicleState(
        x=float(起点[0]), y=float(起点[1]), yaw=初始朝向,
        vx=scenario.initial_speed, vy=0.0, yaw_rate=0.0,
        z=0.0,  # 相对静态平衡的升沉；绝对高程 = 地形高程 + z
        vz=0.0, pitch=0.0, pitch_rate=0.0, roll=0.0, roll_rate=0.0,
    )

    步数 = int(scenario.duration / scenario.dt)
    下次_imu = 0.0
    下次_lidar = 0.0
    下次进度 = progress_every

    imu_records: list[ImuSample] = []
    truth_rows: list[list[float]] = []
    lidar_times: list[float] = []
    lidar_frames: list[dict] = []
    frame_counter = 0

    开始 = time.perf_counter()
    for i in range(步数):
        t = i * scenario.dt
        控制, _ = track_control(state, scenario.route, scenario.controller)
        state, telemetry = step(state, 控制, terrain, scenario.vehicle, scenario.dt)

        if t + 1e-9 >= 下次_imu:
            # IMU 采样时刻严格落在固定网格上（t = k·period），避免因积分步长整除关系
            # 造成「6 ms / 4 ms 交替」的时间抖动（会被质检判为频率不符）。
            采样时刻 = 下次_imu
            imu_records.append(imu_sim.sample(采样时刻, telemetry.accel_body, telemetry.gyro_body))
            下次_imu += imu_sim.period
            rot = _rot_from_state(state)
            v_world = rot @ np.array([state.vx, state.vy, state.vz])
            v_body = rot.T @ v_world
            绝对高程 = float(
                terrain.height(np.array([state.x]), np.array([state.y]))[0]
            ) + state.z
            truth_rows.append(
                [
                    采样时刻, state.x, state.y, 绝对高程, state.roll, state.pitch, state.yaw,
                    v_world[0], v_world[1], v_world[2],
                    v_body[0], v_body[1], v_body[2],
                    math.hypot(state.vx, state.vy),
                ]
            )

        if t + 1e-9 >= 下次_lidar:
            frame = lidar_sim.scan(state, t, rng)
            if frame_counter % max(scenario.lidar_subsample, 1) == 0:
                lidar_times.append(t)
                lidar_frames.append(
                    {
                        "points": np.column_stack([frame.points, frame.intensity]).astype(np.float32),
                        "ring": frame.ring.astype(np.uint16),
                        "rel_time": frame.rel_time.astype(np.float32),
                    }
                )
            frame_counter += 1
            下次_lidar += lidar_sim.period

        if verbose and t >= 下次进度:
            print(f"  进度 {100.0 * t / max(scenario.duration, 1e-9):5.1f}%（仿真时刻 {t:.1f} s）")
            下次进度 += progress_every

    耗时 = time.perf_counter() - 开始
    if verbose:
        print(
            f"  序列 {scenario.sequence_id} 完成：仿真时长 {scenario.duration:.1f} s，"
            f"IMU {len(imu_records)} 帧，点云 {len(lidar_frames)} 帧，耗时 {耗时:.1f} s"
        )

    imu_arrays = {
        "time": np.array([s.time for s in imu_records], dtype=np.float64),
        "accel": np.array([s.accel for s in imu_records], dtype=np.float64),
        "gyro": np.array([s.gyro for s in imu_records], dtype=np.float64),
        "accel_bias": np.array([s.accel_bias for s in imu_records], dtype=np.float64),
        "gyro_bias": np.array([s.gyro_bias for s in imu_records], dtype=np.float64),
        "accel_true": np.array([s.accel_true for s in imu_records], dtype=np.float64),
        "gyro_true": np.array([s.gyro_true for s in imu_records], dtype=np.float64),
    }
    truth_array = np.array(truth_rows, dtype=np.float64)
    truth_arrays = {
        "time": truth_array[:, 0],
        "position": truth_array[:, 1:4],
        "rpy": truth_array[:, 4:7],
        "velocity_world": truth_array[:, 7:10],
        "velocity_body": truth_array[:, 10:13],
        "v_lat": truth_array[:, 11],
        "v_up": truth_array[:, 12],
        "speed": truth_array[:, 13],
    }

    meta = {
        "sequence_id": scenario.sequence_id,
        "terrain_key": scenario.terrain_key,
        "route_name": scenario.route.name,
        "duration_s": scenario.duration,
        "dt_s": scenario.dt,
        "initial_speed_mps": scenario.initial_speed,
        "seed": scenario.seed,
        "imu_rate_hz": scenario.imu.rate_hz,
        "lidar_rate_hz": scenario.lidar.scan_rate_hz,
        "lidar_scans": scenario.lidar.n_scans,
        "lidar_samples": scenario.lidar.horizontal_samples,
        "lidar_subsample": scenario.lidar_subsample,
        "vehicle": asdict(scenario.vehicle),
        "controller": asdict(scenario.controller),
        "imu_params": asdict(scenario.imu),
        "lidar_params": asdict(scenario.lidar),
        "sensor_mount": asdict(scenario.sensor_mount),
        "frames_recorded": len(lidar_frames),
        "imu_frames": len(imu_records),
        "wall_time_s": 耗时,
    }
    return SimulationResult(
        sequence_id=scenario.sequence_id,
        meta=meta,
        imu=imu_arrays,
        truth=truth_arrays,
        lidar_times=np.array(lidar_times, dtype=np.float64),
        lidar_frames=lidar_frames,
    )


def 下次进度(t: float, every: float) -> float:
    """进度打印的时间门槛（返回下一个刻度）。"""
    return (math.floor(t / every) + 1) * every


def save_result(result: SimulationResult, output_dir: Path) -> Path:
    """保存为 npz + meta.json + 轨迹.csv，返回序列目录。"""
    序列目录 = output_dir / result.sequence_id
    序列目录.mkdir(parents=True, exist_ok=True)

    lidar_payload: dict[str, np.ndarray] = {
        "lidar_time": result.lidar_times,
    }
    for idx, frame in enumerate(result.lidar_frames):
        lidar_payload[f"lidar_points_{idx}"] = frame["points"]
        lidar_payload[f"lidar_ring_{idx}"] = frame["ring"]
        lidar_payload[f"lidar_reltime_{idx}"] = frame["rel_time"]
    lidar_payload["lidar_frame_count"] = np.array([len(result.lidar_frames)], dtype=np.int32)

    np.savez_compressed(
        序列目录 / "sim.npz",
        **{f"imu_{k}": v for k, v in result.imu.items()},
        **{f"truth_{k}": v for k, v in result.truth.items()},
        **lidar_payload,
    )
    (序列目录 / "meta.json").write_text(
        json.dumps(result.meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    with (序列目录 / "轨迹.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["时间_s", "x_m", "y_m", "z_m", "横滚_rad", "俯仰_rad", "航向_rad",
             "世界系vx", "世界系vy", "世界系vz", "载体系vx", "载体系v_lat", "载体系v_up", "速度_mps"]
        )
        for row in zip(
            result.truth["time"], result.truth["position"][:, 0], result.truth["position"][:, 1],
            result.truth["position"][:, 2], result.truth["rpy"][:, 0], result.truth["rpy"][:, 1],
            result.truth["rpy"][:, 2], result.truth["velocity_world"][:, 0],
            result.truth["velocity_world"][:, 1], result.truth["velocity_world"][:, 2],
            result.truth["velocity_body"][:, 0], result.truth["v_lat"], result.truth["v_up"],
            result.truth["speed"],
        ):
            writer.writerow([f"{v:.6f}" for v in row])
    return 序列目录
