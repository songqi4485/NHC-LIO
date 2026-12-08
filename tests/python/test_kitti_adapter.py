# -*- coding: utf-8 -*-
"""KITTI Raw 适配器测试（阶段 9）：用合成夹具验证解析、ring/时间估算、速度变换与错误处理。

说明：**未下载任何 KITTI 数据**；夹具在临时目录中按官方文件布局生成，
报告必须写明「接口已实现，真实数据尚未实测」。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

项目根 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(项目根 / "python"))

from nhc_lio.data.kitti import KittiRawAdapter, KittiRawConfig  # noqa: E402

扫描周期 = 0.1
帧数 = 3
OXTS帧数 = 30


def _写标定(path: Path, 旋转: np.ndarray, 平移: np.ndarray) -> None:
    行 = ["calib_time: 09-Jan-2012 13:57:47"]
    行.append("R: " + " ".join(f"{v:.6f}" for v in 旋转.ravel()))
    行.append("T: " + " ".join(f"{v:.6f}" for v in 平移.ravel()))
    path.write_text("\n".join(行), encoding="utf-8")


def _造夹具(root: Path) -> Path:
    drive = root / "2011_09_26_drive_test_sync"
    (drive / "velodyne_points" / "data").mkdir(parents=True, exist_ok=True)
    (drive / "oxts" / "data").mkdir(parents=True, exist_ok=True)

    旋转 = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    _写标定(drive / "calib_imu_to_velo.txt", 旋转, np.array([0.1, -0.2, 0.3]))

    雷达时刻 = [f"2011-09-26 13:02:39.{k * 100_000_000:09d}" for k in range(帧数)]
    (drive / "velodyne_points" / "timestamps.txt").write_text("\n".join(雷达时刻), encoding="utf-8")

    oxts时刻 = []
    for k in range(OXTS帧数):
        秒 = 39 + k // 10
        纳秒 = (k % 10) * 100_000_000
        oxts时刻.append(f"2011-09-26 13:02:{秒}.{纳秒:09d}")
    (drive / "oxts" / "timestamps.txt").write_text("\n".join(oxts时刻), encoding="utf-8")

    rng = np.random.default_rng(7)
    for k in range(帧数):
        点数 = 500
        方位 = rng.uniform(-np.pi, np.pi, 点数)
        俯仰 = np.deg2rad(rng.uniform(-24.0, 1.5, 点数))
        距离 = rng.uniform(2.0, 60.0, 点数)
        xyz = np.stack([
            距离 * np.cos(俯仰) * np.cos(方位),
            距离 * np.cos(俯仰) * np.sin(方位),
            距离 * np.sin(俯仰),
        ], axis=1)
        强度 = rng.uniform(0.0, 1.0, 点数)
        数据 = np.column_stack([xyz, 强度]).astype(np.float32)
        数据.tofile(drive / "velodyne_points" / "data" / f"{k:010d}.bin")

    for k in range(OXTS帧数):
        数值 = np.zeros(30)
        数值[0] = 49.0 + 1e-5 * k      # lat
        数值[1] = 8.43 + 1e-5 * k      # lon
        数值[2] = 110.0 + 0.05 * k     # alt
        数值[3:6] = [0.01, -0.02, 0.5]  # roll, pitch, yaw
        数值[8] = 12.0                 # vf
        数值[9] = 0.25                 # vl
        数值[10] = -0.05               # vu
        数值[14:17] = [0.4, -0.2, 9.81]   # af, al, au（OXTS 实测载体系比力）
        数值[20:23] = [0.01, -0.02, 0.15]  # wf, wl, wu（OXTS 实测载体系角速度）
        (drive / "oxts" / "data" / f"{k:010d}.txt").write_text(
            " ".join(f"{v:.6f}" for v in 数值), encoding="utf-8"
        )
    return root


def _配置(root: Path) -> KittiRawConfig:
    return KittiRawConfig(
        root=root,
        drive="2011_09_26_drive_test_sync",
        git_sha="test",
        data_version="kitti-fixture",
        n_scans=64,
        vertical_min_deg=-24.8,
        vertical_max_deg=2.0,
        scan_period_s=扫描周期,
        lidar_range_min=1.0,
        lidar_range_max=120.0,
        imu_rate_hz=100.0,
    )


def test_元数据与序列加载(tmp_path: Path) -> None:
    root = _造夹具(tmp_path)
    adapter = KittiRawAdapter(_配置(root))
    metas = adapter.list_sequences()
    assert len(metas) == 1
    assert metas[0].source == "kitti_raw"
    assert metas[0].lidar_rate_hz == pytest.approx(10.0)

    seq = adapter.load_sequence(metas[0].sequence_id)
    assert len(seq.lidar_frames) == 帧数
    assert seq.imu_time.size == OXTS帧数
    assert np.all(np.diff(seq.imu_time) > 0), "OXTS 时间必须严格递增"


def test_ring与逐点时间合法(tmp_path: Path) -> None:
    adapter = KittiRawAdapter(_配置(_造夹具(tmp_path)))
    seq = adapter.load_sequence(adapter.list_sequences()[0].sequence_id)
    for 帧 in seq.lidar_frames:
        assert 帧["points"].shape[1] == 4
        assert 帧["ring"].dtype == np.uint16
        assert 帧["ring"].max() < 64
        assert 帧["rel_time"].min() >= 0.0
        assert 帧["rel_time"].max() < 扫描周期 + 1e-6
        assert np.all(np.diff(帧["rel_time"]) >= -1e-9), "点级时间必须单调不减"


def test_速度变换保持模长且确经旋转(tmp_path: Path) -> None:
    adapter = KittiRawAdapter(_配置(_造夹具(tmp_path)))
    seq = adapter.load_sequence(adapter.list_sequences()[0].sequence_id)
    # 原始 (vf, vl, vu) = (12, 0.25, -0.05)
    原始 = np.array([12.0, 0.25, -0.05])
    旋转 = adapter._calib_imu_to_velo()[:3, :3]
    期望 = 旋转 @ 原始
    assert np.allclose(seq.velocity_body[0], 期望, atol=1e-6)
    assert np.linalg.norm(seq.velocity_body[0]) == pytest.approx(np.linalg.norm(原始), abs=1e-6)
    # v_lat / v_up 必须是变换后的 y/z 分量（而不是原始 vl/vu）
    assert seq.v_lat[0] == pytest.approx(期望[1])
    assert seq.v_up[0] == pytest.approx(期望[2])


def test_缺失文件报错(tmp_path: Path) -> None:
    root = _造夹具(tmp_path)
    (root / "2011_09_26_drive_test_sync" / "velodyne_points" / "timestamps.txt").unlink()
    adapter = KittiRawAdapter(_配置(root))
    with pytest.raises(FileNotFoundError):
        adapter.load_sequence(adapter.list_sequences()[0].sequence_id)


def test_OXTS字段数异常报错(tmp_path: Path) -> None:
    root = _造夹具(tmp_path)
    drive = root / "2011_09_26_drive_test_sync"
    (drive / "oxts" / "data" / "0000000005.txt").write_text("1 2 3", encoding="utf-8")
    adapter = KittiRawAdapter(_配置(root))
    with pytest.raises(ValueError):
        adapter.load_sequence(adapter.list_sequences()[0].sequence_id)


def test_公共导出与ENU米制和实测IMU字段(tmp_path: Path) -> None:
    """验证 data.__init__ 导出真实类、共同时间零点、ENU 投影及 OXTS 实测 IMU 读取。"""
    from nhc_lio.data import KittiRawAdapter as PublicKittiAdapter
    from nhc_lio.data import KittiRawConfig as PublicKittiConfig

    assert PublicKittiAdapter is KittiRawAdapter
    assert PublicKittiConfig is KittiRawConfig

    root = _造夹具(tmp_path)
    drive = root / "2011_09_26_drive_test_sync"
    # 把标定文件移到日期父目录（官方 KITTI Raw 布局），验证父目录回退发现
    (drive / "calib_imu_to_velo.txt").replace(root / "calib_imu_to_velo.txt")
    # 给点云时间戳引入 0.05 s 相位偏移（仍保持 10 Hz），验证共同时间零点保留相位差
    雷达时刻 = [f"2011-09-26 13:02:39.{k * 100_000_000 + 50_000_000:09d}" for k in range(帧数)]
    (drive / "velodyne_points" / "timestamps.txt").write_text("\n".join(雷达时刻), encoding="utf-8")

    adapter = PublicKittiAdapter(_配置(root))
    meta = adapter.list_sequences()[0]
    assert meta.duration == pytest.approx(2.9, abs=1e-3)

    seq = adapter.load_sequence(meta.sequence_id)
    assert seq.lidar_time[0] - seq.imu_time[0] == pytest.approx(0.05, abs=1e-6)
    # 局部 ENU 首帧在原点且为米制（不是原始经纬度 49.0 / 8.43）
    assert np.allclose(seq.position[0], [0.0, 0.0, 0.0], atol=1e-9)
    assert 0.5 < seq.position[1, 0] < 2.0 and 0.5 < seq.position[1, 1] < 2.0
    assert seq.position[1, 2] == pytest.approx(0.05, abs=1e-6)
    # 必须直接读取 OXTS 实测 af/al/au 与 wf/wl/wu，而非速度/姿态差分（差分在常值夹具下为 0）
    assert np.allclose(seq.imu_acc[0], [0.4, -0.2, 9.81], atol=1e-6)
    assert np.allclose(seq.imu_gyr[0], [0.01, -0.02, 0.15], atol=1e-6)
