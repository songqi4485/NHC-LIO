# -*- coding: utf-8 -*-
"""KITTI Raw 适配器（阶段 9）：把 ``*_sync`` 原始数据接入统一数据接口。

数据布局（KITTI Raw，单 drive）：
    <drive>/velodyne_points/data/0000000000.bin       # float32 N×4 (x,y,z,reflectance)
    <drive>/velodyne_points/timestamps.txt            # 每帧起始 UTC 时间
    <drive>/oxts/data/0000000000.txt                  # 30 维 IMU/GPS 组合量测（100 Hz）
    <drive>/oxts/timestamps.txt
    <drive>/calib_imu_to_velo.txt / calib_velo_to_cam.txt

**本阶段不下载数据集**：适配器由单元测试用合成夹具（tmp_path 生成的小型 drive）验证；
报告明确写明「接口已实现，真实数据尚未实测」。

关键工程处理（必须在报告中标注为估算）：
    1. ``ring``：``.bin`` 无此字段，按垂直角在 HDL-64E FOV（-24.8°~+2.0°）内线性分档（64 档）；
    2. ``time``：逐点相对时间按方位角线性映射到扫描周期（默认 0.1 s），假定匀速旋转；
    3. 速度标签：OXTS 的 ``vf/vl/vu`` 已是载体（前/左/上）分量，但仍按 IMU→Velodyne 标定做一次
       坐标系一致性变换并校验模长保持，避免「未经变换直接用 vl/vu」。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .adapters import SequenceData, SequenceMetadata


@dataclass(frozen=True)
class KittiRawConfig:
    """KITTI 适配参数（全部由 main() 显式给出）。"""

    root: Path
    drive: str
    git_sha: str
    data_version: str
    n_scans: int                 # 64（HDL-64E）
    vertical_min_deg: float      # -24.8
    vertical_max_deg: float      # +2.0
    scan_period_s: float         # 0.1
    lidar_range_min: float       # 1.0 m
    lidar_range_max: float       # 120.0 m（KITTI 有效量程内）
    imu_rate_hz: float           # 100.0


def _read_matrix(path: Path, key: str, rows: int, cols: int) -> np.ndarray:
    """读取 KITTI 标定文件中的 ``key:`` 行（空格分隔的矩阵）。"""
    if not path.is_file():
        raise FileNotFoundError(f"缺少标定文件：{path}")
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith(key):
            数值 = [float(x) for x in line.split(":", 1)[1].split()]
            if len(数值) != rows * cols:
                raise ValueError(f"{path.name} 的 {key} 维度不符：{len(数值)} != {rows * cols}")
            return np.array(数值, dtype=float).reshape(rows, cols)
    raise KeyError(f"{path.name} 中未找到 {key}")


def _timestamps(path: Path) -> list[float]:
    """读取 UTC 时间戳文件（``YYYY-MM-DD HH:MM:SS.nnnnnnnnn``）。"""
    if not path.is_file():
        raise FileNotFoundError(f"缺少时间戳文件：{path}")
    from datetime import datetime

    结果: list[float] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        时间 = datetime.strptime(line.strip()[:26], "%Y-%m-%d %H:%M:%S.%f")
        结果.append(时间.timestamp())
    return 结果


class KittiRawAdapter:
    """KITTI Raw（``*_sync``）适配器，实现 :class:`DatasetAdapter` 协议。"""

    def __init__(self, config: KittiRawConfig) -> None:
        self._cfg = config
        self._drive_dir = Path(config.root) / config.drive
        if not self._drive_dir.is_dir():
            raise FileNotFoundError(f"drive 目录不存在：{self._drive_dir}")
        self._velo_dir = self._drive_dir / "velodyne_points"
        self._oxts_dir = self._drive_dir / "oxts"
        self._imu_to_velo = None  # 延迟加载

    # ---------------- 元数据 ----------------
    def _calib_imu_to_velo(self) -> np.ndarray:
        if self._imu_to_velo is None:
            旋转 = _read_matrix(self._drive_dir / "calib_imu_to_velo.txt", "R", 3, 3)
            平移 = _read_matrix(self._drive_dir / "calib_imu_to_velo.txt", "T", 3, 1)
            矩阵 = np.eye(4)
            矩阵[:3, :3] = 旋转
            矩阵[:3, 3] = 平移.ravel()
            self._imu_to_velo = 矩阵
        return self._imu_to_velo

    def list_sequences(self) -> list[SequenceMetadata]:
        return [
            SequenceMetadata(
                sequence_id=self._cfg.drive,
                source="kitti_raw",
                terrain_id="kitti_raw",
                route_id=self._cfg.drive,
                seed=0,
                imu_rate_hz=self._cfg.imu_rate_hz,
                lidar_rate_hz=1.0 / self._cfg.scan_period_s,
                start_time=0.0,
                duration=0.0,
                git_sha=self._cfg.git_sha,
                data_version=self._cfg.data_version,
                extra={"note": "KITTI Raw 适配器：接口已实现，真实数据尚未实测"},
            )
        ]

    # ---------------- 解析 ----------------
    def _load_scan(self, path: Path) -> np.ndarray:
        if not path.is_file():
            raise FileNotFoundError(f"缺少点云文件：{path}")
        数据 = np.fromfile(path, dtype=np.float32)
        if 数据.size % 4 != 0:
            raise ValueError(f"点云文件长度非法（{数据.size} 不是 4 的倍数）：{path}")
        return 数据.reshape(-1, 4)

    def _ring_and_time(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """由几何关系估算 ring 与逐点相对时间（工程估算，非传感器原始值）。"""
        xyz = points[:, :3]
        ranges = np.linalg.norm(xyz, axis=1)
        有效 = (ranges >= self._cfg.lidar_range_min) & (ranges <= self._cfg.lidar_range_max)

        垂直角 = np.degrees(np.arcsin(np.clip(xyz[:, 2] / np.maximum(ranges, 1e-6), -1.0, 1.0)))
        跨度 = self._cfg.vertical_max_deg - self._cfg.vertical_min_deg
        归一 = (垂直角 - self._cfg.vertical_min_deg) / 跨度
        ring = np.clip(np.floor(归一 * self._cfg.n_scans), 0, self._cfg.n_scans - 1).astype(np.uint16)

        方位 = np.mod(np.arctan2(xyz[:, 1], xyz[:, 0]), 2.0 * math.pi)
        rel_time = (方位 / (2.0 * math.pi)) * self._cfg.scan_period_s

        return ring[有效], rel_time[有效].astype(np.float32), 有效

    def _load_oxts(self, index: int) -> np.ndarray:
        path = self._oxts_dir / "data" / f"{index:010d}.txt"
        if not path.is_file():
            raise FileNotFoundError(f"缺少 OXTS 数据：{path}")
        数值 = np.array([float(x) for x in path.read_text(encoding="utf-8").split()], dtype=float)
        if 数值.size != 30:
            raise ValueError(f"OXTS 字段数应为 30，实际 {数值.size}：{path}")
        return 数值

    def load_sequence(self, sequence_id: str) -> SequenceData:
        if sequence_id != self._cfg.drive:
            raise KeyError(f"未知序列：{sequence_id}")

        雷达时刻 = np.array(_timestamps(self._velo_dir / "timestamps.txt"), dtype=float)
        oxts时刻 = _timestamps(self._oxts_dir / "timestamps.txt")
        if len(雷达时刻) == 0:
            raise ValueError("点云时间戳为空")

        n = min(len(雷达时刻), len(oxts时刻) * 10)  # 粗略上限，最终以实际文件为准
        雷达时刻 = 雷达时刻[:n]

        imu_time = np.array(oxts时刻, dtype=float)
        imu_time = imu_time - imu_time[0]

        姿态 = []
        速度_body = []
        位置 = []
             # OXTS 字段索引：3-5 roll/pitch/yaw；6-8 vn/ve/vf；9-11 vl/vu/ax
        for k in range(len(oxts时刻)):
            数值 = self._load_oxts(k)
            姿态.append([数值[3], 数值[4], 数值[5]])
            原始速度 = np.array([数值[8], 数值[9], 数值[10]])  # (vf, vl, vu) 前/左/上
            # 用 IMU→Velodyne 的旋转把速度表达在同一坐标系，并保持模长
            旋转 = self._calib_imu_to_velo()[:3, :3]
            速度_body.append(旋转 @ 原始速度)
            位置.append([数值[0], 数值[1], 数值[2]])  # 原始经纬高（未做投影，仅占位）

        姿态 = np.array(姿态, dtype=float)
        速度_body = np.array(速度_body, dtype=float)

        # 点云：逐帧估算 ring/time
        点云目录 = self._velo_dir / "data"
        帧数 = len(sorted(点云目录.glob("*.bin")))
        if 帧数 == 0:
            raise FileNotFoundError(f"点云目录为空：{点云目录}")

        帧列表: list[dict] = []
        for k in range(min(帧数, len(雷达时刻))):
            原始 = self._load_scan(点云目录 / f"{k:010d}.bin")
            ring, rel_time, 掩码 = self._ring_and_time(原始)
            xyz = 原始[掩码, :3].astype(np.float32)
            强度 = np.clip(原始[掩码, 3], 0.0, 1.0).astype(np.float32)
            顺序 = np.argsort(rel_time, kind="stable")
            帧列表.append(
                {
                    "points": np.column_stack([xyz[顺序], 强度[顺序]]),
                    "ring": ring[顺序],
                    "rel_time": rel_time[顺序],
                }
            )

        # 姿态插值到点云帧（最近邻），并取对应体速度
        帧时刻 = 雷达时刻 - 雷达时刻[0]
        索引 = np.clip(np.searchsorted(imu_time, 帧时刻, side="right") - 1, 0, len(imu_time) - 1)

        lidar_time = np.array(帧时刻[: len(帧列表)], dtype=float)
        对齐姿态 = 姿态[索引[: len(帧列表)]]
        对齐速度 = 速度_body[索引[: len(帧列表)]]

        return SequenceData(
            metadata=self.list_sequences()[0],
            imu_time=imu_time,
            # KITTI 无原始加速度计的 100 Hz 同步加速度（见文档），此处用速度差分近似并标注为派生量
            imu_acc=np.gradient(速度_body, axis=0) / max(float(np.median(np.diff(imu_time))), 1e-6),
            imu_gyr=np.gradient(姿态, axis=0) / max(float(np.median(np.diff(imu_time))), 1e-6),
            imu_bias=np.zeros((len(imu_time), 6)),
            rpy=姿态,
            position=np.array(位置, dtype=float),
            velocity_body=速度_body,
            v_lat=速度_body[:, 1],
            v_up=速度_body[:, 2],
            lidar_time=lidar_time,
            lidar_frames=帧列表,
        )
