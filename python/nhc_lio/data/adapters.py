# -*- coding: utf-8 -*-
"""统一数据接口：把「仿真 / KITTI / rosbag2」等来源抽象为同一组结构。

设计目标（任务书阶段四）：
    - 训练、因子、评估模块**只依赖本模块的数据结构**，不直接读仿真器私有格式；
    - 每条序列带完整元数据（序列 ID、地形、路线、种子、传感器参数、Git SHA）；
    - 统一提供：时间戳、IMU 原始/校正量、姿态、参考位姿、车体系速度、点云（可选）。

约定：
    - 时间单位 s；长度 m；角度 rad；
    - 载体系与 KITTI OXTS / LIO-SAM 一致（x 前、y 左、z 上），因此 ``v_lat = v_body[1]``、``v_up = v_body[2]``；
    - ``imu_acc`` 为**含零偏与噪声的原始测量**，``imu_acc_corrected`` 为去零偏后的估计（由 ``imu_bias`` 得到）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class SequenceMetadata:
    """序列元数据（所有来源统一）。"""

    sequence_id: str
    source: str                      # simulation / kitti_raw / rosbag2
    terrain_id: str
    route_id: str
    seed: int
    imu_rate_hz: float
    lidar_rate_hz: float
    start_time: float
    duration: float
    git_sha: str
    data_version: str
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "sequence_id": self.sequence_id,
            "source": self.source,
            "terrain_id": self.terrain_id,
            "route_id": self.route_id,
            "seed": self.seed,
            "imu_rate_hz": self.imu_rate_hz,
            "lidar_rate_hz": self.lidar_rate_hz,
            "start_time": self.start_time,
            "duration": self.duration,
            "git_sha": self.git_sha,
            "data_version": self.data_version,
            "extra": self.extra,
        }


@dataclass(frozen=True)
class SequenceData:
    """一条完整序列的数据（数组均为 NumPy）。"""

    metadata: SequenceMetadata
    imu_time: np.ndarray            # (N,)
    imu_acc: np.ndarray             # (N,3) 原始比力
    imu_gyr: np.ndarray             # (N,3) 原始角速度
    imu_bias: np.ndarray            # (N,6) [acc_bias(3), gyr_bias(3)]
    rpy: np.ndarray                 # (N,3) roll,pitch,yaw
    position: np.ndarray            # (N,3) 世界系
    velocity_body: np.ndarray       # (N,3) 载体系
    v_lat: np.ndarray               # (N,)
    v_up: np.ndarray                # (N,)
    lidar_time: np.ndarray | None = None
    lidar_frames: list[dict] | None = None

    @property
    def imu_acc_corrected(self) -> np.ndarray:
        """去零偏后的加速度（工程近似：使用仿真零偏真值 / KITTI 静态估计）。"""
        return self.imu_acc - self.imu_bias[:, :3]

    @property
    def imu_gyr_corrected(self) -> np.ndarray:
        return self.imu_gyr - self.imu_bias[:, 3:]

    @property
    def size(self) -> int:
        return int(self.imu_time.size)


class DatasetAdapter(Protocol):
    """数据适配器协议：任何来源都必须实现以下能力。"""

    def list_sequences(self) -> list[SequenceMetadata]: ...

    def load_sequence(self, sequence_id: str) -> SequenceData: ...


class SimulationAdapter:
    """仿真数据适配器：读取 ``<root>/<sequence_id>/sim.npz`` 与 ``meta.json``。"""

    def __init__(self, root: Path, git_sha: str, data_version: str) -> None:
        self._root = Path(root)
        self._git_sha = git_sha
        self._data_version = data_version
        if not self._root.is_dir():
            raise FileNotFoundError(f"仿真数据根目录不存在：{self._root}")

    def _sequence_dirs(self) -> list[Path]:
        return sorted([p for p in self._root.iterdir() if (p / "sim.npz").is_file()])

    def list_sequences(self) -> list[SequenceMetadata]:
        metas: list[SequenceMetadata] = []
        for 目录 in self._sequence_dirs():
            meta_path = 目录 / "meta.json"
            if not meta_path.is_file():
                raise FileNotFoundError(f"缺少 meta.json：{目录}")
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            metas.append(
                SequenceMetadata(
                    sequence_id=raw["sequence_id"],
                    source="simulation",
                    terrain_id=raw["terrain_key"],
                    route_id=raw["route_name"],
                    seed=int(raw["seed"]),
                    imu_rate_hz=float(raw["imu_rate_hz"]),
                    lidar_rate_hz=float(raw["lidar_rate_hz"]),
                    start_time=0.0,
                    duration=float(raw["duration_s"]),
                    git_sha=self._git_sha,
                    data_version=self._data_version,
                    extra={
                        "lidar_scans": raw["lidar_scans"],
                        "lidar_samples": raw["lidar_samples"],
                        "vehicle": raw["vehicle"],
                        "imu_params": raw["imu_params"],
                    },
                )
            )
        return metas

    def load_sequence(self, sequence_id: str) -> SequenceData:
        目录 = self._root / sequence_id
        npz_path = 目录 / "sim.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"序列不存在：{npz_path}")
        meta = next(m for m in self.list_sequences() if m.sequence_id == sequence_id)
        data = np.load(npz_path)

        frame_count = int(data["lidar_frame_count"][0]) if "lidar_frame_count" in data else 0
        frames: list[dict] = []
        for idx in range(frame_count):
            frames.append(
                {
                    "points": data[f"lidar_points_{idx}"],
                    "ring": data[f"lidar_ring_{idx}"],
                    "rel_time": data[f"lidar_reltime_{idx}"],
                }
            )
        return SequenceData(
            metadata=meta,
            imu_time=data["imu_time"],
            imu_acc=data["imu_accel"],
            imu_gyr=data["imu_gyro"],
            imu_bias=np.concatenate([data["imu_accel_bias"], data["imu_gyro_bias"]], axis=1),
            rpy=data["truth_rpy"],
            position=data["truth_position"],
            velocity_body=data["truth_velocity_body"],
            v_lat=data["truth_v_lat"],
            v_up=data["truth_v_up"],
            lidar_time=data["lidar_time"] if frame_count else None,
            lidar_frames=frames or None,
        )


class KittiRawAdapter:
    """KITTI Raw 适配器（阶段九实现细节：``.bin`` 解析、ring/逐点时间估算、OXTS 转车体系速度）。

    本阶段仅提供结构占位与清晰的错误提示，避免「声称已实现但实际未运行」。
    """

    def __init__(self, root: Path, git_sha: str, data_version: str) -> None:
        self._root = root
        self._git_sha = git_sha
        self._data_version = data_version

    def list_sequences(self) -> list[SequenceMetadata]:
        raise NotImplementedError(
            "KITTI Raw 适配器将在阶段九实现（需先研究 .bin/OXTS 字段与坐标系）"
        )

    def load_sequence(self, sequence_id: str) -> SequenceData:
        raise NotImplementedError("KITTI Raw 适配器将在阶段九实现")


class Rosbag2Adapter:
    """rosbag2 适配器占位（阶段九实现；需 rosbag2_py 与 ROS 2 环境）。"""

    def __init__(self, root: Path, git_sha: str, data_version: str) -> None:
        self._root = root
        self._git_sha = git_sha
        self._data_version = data_version

    def list_sequences(self) -> list[SequenceMetadata]:
        raise NotImplementedError("rosbag2 适配器需要 ROS 2 环境（当前阻塞 B1）")

    def load_sequence(self, sequence_id: str) -> SequenceData:
        raise NotImplementedError("rosbag2 适配器需要 ROS 2 环境（当前阻塞 B1）")


class CalibrationProvider:
    """标定信息提供者：IMU/LiDAR 外参与时间偏移。"""

    def __init__(self, translation: np.ndarray, rotation_rpy: np.ndarray, time_offset: float) -> None:
        self.translation = np.asarray(translation, dtype=float).reshape(3)
        self.rotation_rpy = np.asarray(rotation_rpy, dtype=float).reshape(3)
        self.time_offset = float(time_offset)

    def to_dict(self) -> dict:
        return {
            "translation_m": self.translation.tolist(),
            "rotation_rpy_rad": self.rotation_rpy.tolist(),
            "time_offset_s": self.time_offset,
        }


class GroundTruthProvider:
    """参考真值提供者：包装序列真值，供评估模块统一取用。"""

    def __init__(self, data: SequenceData) -> None:
        self._data = data

    def pose(self) -> np.ndarray:
        """返回 (N,4,4) 位姿矩阵（世界系，ZYX 欧拉角）。"""
        out = np.tile(np.eye(4), (self._data.size, 1, 1))
        cr, sr = np.cos(self._data.rpy[:, 0]), np.sin(self._data.rpy[:, 0])
        cp, sp = np.cos(self._data.rpy[:, 1]), np.sin(self._data.rpy[:, 1])
        cy, sy = np.cos(self._data.rpy[:, 2]), np.sin(self._data.rpy[:, 2])
        rot = np.empty((self._data.size, 3, 3))
        rot[:, 0, 0] = cy * cp
        rot[:, 0, 1] = cy * sp * sr - sy * cr
        rot[:, 0, 2] = cy * sp * cr + sy * sr
        rot[:, 1, 0] = sy * cp
        rot[:, 1, 1] = sy * sp * sr + cy * cr
        rot[:, 1, 2] = sy * sp * cr - cy * sr
        rot[:, 2, 0] = -sp
        rot[:, 2, 1] = cp * sr
        rot[:, 2, 2] = cp * cr
        out[:, :3, :3] = rot
        out[:, :3, 3] = self._data.position
        return out
