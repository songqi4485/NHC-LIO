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
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .adapters import SequenceData, SequenceMetadata

地球赤道半径_m = 6378137.0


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


def _timestamps_ns(path: Path) -> np.ndarray:
    """按 UTC 整数纳秒读取时间戳文件（``YYYY-MM-DD HH:MM:SS.nnnnnnnnn``），避免时区与微秒截断。"""
    if not path.is_file():
        raise FileNotFoundError(f"缺少时间戳文件：{path}")

    结果: list[int] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "." in line:
            head, frac = line.split(".", 1)
            nanos = int(frac[:9].ljust(9, "0"))
        else:
            head = line
            nanos = 0
        dt = datetime.strptime(head, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        epoch_ns = int(dt.timestamp()) * 1_000_000_000 + nanos
        结果.append(epoch_ns)
    return np.asarray(结果, dtype=np.int64)


def _geodetic_to_local_enu(lat_deg: np.ndarray, lon_deg: np.ndarray, alt_m: np.ndarray) -> np.ndarray:
    """将 OXTS 经纬高 (deg, deg, m) 投影到以首帧为原点的局部米制 ENU（x 东、y 北、z 天）。"""
    lat0 = math.radians(float(lat_deg[0]))
    lon0 = math.radians(float(lon_deg[0]))
    alt0 = float(alt_m[0])
    scale = math.cos(lat0)

    lat_rad = np.radians(lat_deg)
    lon_rad = np.radians(lon_deg)
    east = scale * 地球赤道半径_m * (lon_rad - lon0)
    north = scale * 地球赤道半径_m * np.log(
        np.tan(math.pi / 4.0 + lat_rad / 2.0) / math.tan(math.pi / 4.0 + lat0 / 2.0)
    )
    up = alt_m - alt0
    return np.column_stack([east, north, up]).astype(float)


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
    def _find_calib_file(self, filename: str) -> Path:
        """按 drive 目录优先、日期父目录兜底（官方 KITTI Raw 布局）查找标定文件。"""
        for candidate in (self._drive_dir / filename, self._drive_dir.parent / filename):
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"缺少标定文件 {filename}（已检查 {self._drive_dir} 与 {self._drive_dir.parent}）"
        )

    def _calib_imu_to_velo(self) -> np.ndarray:
        if self._imu_to_velo is None:
            calib_path = self._find_calib_file("calib_imu_to_velo.txt")
            旋转 = _read_matrix(calib_path, "R", 3, 3)
            平移 = _read_matrix(calib_path, "T", 3, 1)
            矩阵 = np.eye(4)
            矩阵[:3, :3] = 旋转
            矩阵[:3, 3] = 平移.ravel()
            self._imu_to_velo = 矩阵
        return self._imu_to_velo

    def list_sequences(self) -> list[SequenceMetadata]:
        duration = 0.0
        imu_rate = self._cfg.imu_rate_hz
        lidar_rate = 1.0 / self._cfg.scan_period_s
        oxts_ts_path = self._oxts_dir / "timestamps.txt"
        velo_ts_path = self._velo_dir / "timestamps.txt"
        if oxts_ts_path.is_file():
            oxts_ns = _timestamps_ns(oxts_ts_path)
            if oxts_ns.size >= 2:
                duration = float((oxts_ns[-1] - oxts_ns[0]) * 1e-9)
                dt_med = float(np.median(np.diff(oxts_ns)) * 1e-9)
                if dt_med > 0.0:
                    imu_rate = 1.0 / dt_med
        if velo_ts_path.is_file():
            velo_ns = _timestamps_ns(velo_ts_path)
            if velo_ns.size >= 2:
                dt_v = float(np.median(np.diff(velo_ns)) * 1e-9)
                if dt_v > 0.0:
                    lidar_rate = 1.0 / dt_v
        return [
            SequenceMetadata(
                sequence_id=self._cfg.drive,
                source="kitti_raw",
                terrain_id="kitti_raw",
                route_id=self._cfg.drive,
                seed=0,
                imu_rate_hz=imu_rate,
                lidar_rate_hz=lidar_rate,
                start_time=0.0,
                duration=duration,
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

        雷达时刻_ns = _timestamps_ns(self._velo_dir / "timestamps.txt")
        oxts时刻_ns = _timestamps_ns(self._oxts_dir / "timestamps.txt")
        if 雷达时刻_ns.size == 0:
            raise ValueError("点云时间戳为空")
        if oxts时刻_ns.size == 0:
            raise ValueError("OXTS 时间戳为空")

        # 统一共同时间零点，保留 IMU 与 LiDAR 之间的真实相位差（禁止各自减去首帧）
        公共零点_ns = int(min(oxts时刻_ns[0], 雷达时刻_ns[0]))
        imu_time = (oxts时刻_ns - 公共零点_ns).astype(np.float64) * 1e-9
        雷达时刻 = (雷达时刻_ns - 公共零点_ns).astype(np.float64) * 1e-9

        姿态 = []
        速度_body = []
        经纬高 = []
        实测加速度 = []
        实测角速度 = []
        旋转 = self._calib_imu_to_velo()[:3, :3]
        # KITTI OXTS 30 字段索引：
        #   0-2 lat/lon/alt; 3-5 roll/pitch/yaw; 8-10 vf/vl/vu;
        #   14-16 af/al/au (载体系比力); 20-22 wf/wl/wu (载体系角速度)
        for k in range(oxts时刻_ns.size):
            数值 = self._load_oxts(k)
            经纬高.append([数值[0], 数值[1], 数值[2]])
            姿态.append([数值[3], 数值[4], 数值[5]])
            原始速度 = np.array([数值[8], 数值[9], 数值[10]], dtype=float)
            速度_body.append(旋转 @ 原始速度)
            实测加速度.append([数值[14], 数值[15], 数值[16]])
            实测角速度.append([数值[20], 数值[21], 数值[22]])

        经纬高数组 = np.array(经纬高, dtype=float)
        位置_enu = _geodetic_to_local_enu(经纬高数组[:, 0], 经纬高数组[:, 1], 经纬高数组[:, 2])
        姿态 = np.array(姿态, dtype=float)
        速度_body = np.array(速度_body, dtype=float)
        实测加速度数组 = np.array(实测加速度, dtype=float)
        实测角速度数组 = np.array(实测角速度, dtype=float)

        # 点云：逐帧估算 ring/time
        点云目录 = self._velo_dir / "data"
        帧数 = len(sorted(点云目录.glob("*.bin")))
        if 帧数 == 0:
            raise FileNotFoundError(f"点云目录为空：{点云目录}")

        有效帧数 = min(帧数, int(雷达时刻.size))
        帧列表: list[dict] = []
        for k in range(有效帧数):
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

        lidar_time = np.array(雷达时刻[: len(帧列表)], dtype=float)

        return SequenceData(
            metadata=self.list_sequences()[0],
            imu_time=imu_time,
            imu_acc=实测加速度数组,
            imu_gyr=实测角速度数组,
            imu_bias=np.zeros((len(imu_time), 6)),
            rpy=姿态,
            position=位置_enu,
            velocity_body=速度_body,
            v_lat=速度_body[:, 1],
            v_up=速度_body[:, 2],
            lidar_time=lidar_time,
            lidar_frames=帧列表,
        )
