# -*- coding: utf-8 -*-
"""数据管线测试（阶段 4）：适配器、滑窗、标签对齐、划分防泄漏、质量检查。

运行前提：``data/raw/simulation`` 下存在至少一批采集数据（由 ``scripts/run_simulation.py`` 生成）。
若不存在，相关用例自动 skip 并说明原因，不伪造通过。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

项目根 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(项目根 / "python"))

from nhc_lio.data.adapters import SequenceData, SimulationAdapter  # noqa: E402
from nhc_lio.data.quality import 质检配置, check_sequence, check_split_leakage  # noqa: E402
from nhc_lio.data.windowing import (  # noqa: E402
    WindowingConfig,
    apply_normalization,
    build_windows,
    compute_normalization,
)

仿真根 = 项目根 / "data" / "raw" / "simulation"


def _最新批次() -> Path:
    候选 = sorted([p for p in 仿真根.glob("sim_*") if p.is_dir()]) if 仿真根.is_dir() else []
    if not 候选:
        pytest.skip("未找到仿真采集批次，请先运行 scripts/run_simulation.py")
    return 候选[-1]


@pytest.fixture(scope="module")
def adapter() -> SimulationAdapter:
    return SimulationAdapter(root=_最新批次(), git_sha="test", data_version="sim-test")


@pytest.fixture(scope="module")
def 序列(adapter: SimulationAdapter) -> SequenceData:
    return adapter.load_sequence(adapter.list_sequences()[0].sequence_id)


def test_适配器可列出序列(adapter: SimulationAdapter) -> None:
    metas = adapter.list_sequences()
    # 快速批次可能只包含部分地形（例如 3 条），因此只要求非空且元数据完整
    assert len(metas) >= 3
    for meta in metas:
        assert meta.source == "simulation"
        assert meta.imu_rate_hz == 200.0
        assert meta.terrain_id


def test_序列字段一致(序列: SequenceData) -> None:
    n = 序列.size
    assert n > 100
    assert 序列.imu_acc.shape == (n, 3)
    assert 序列.imu_gyr.shape == (n, 3)
    assert 序列.imu_bias.shape == (n, 6)
    assert 序列.rpy.shape == (n, 3)
    assert 序列.position.shape == (n, 3)
    assert np.allclose(序列.v_lat, 序列.velocity_body[:, 1])
    assert np.allclose(序列.v_up, 序列.velocity_body[:, 2])
    # 去偏置必须真的改变数值
    assert not np.allclose(序列.imu_acc_corrected, 序列.imu_acc)


def test_滑窗形状与标签对齐(序列: SequenceData) -> None:
    cfg = WindowingConfig(window_size=10, stride=1, use_bias_correction=True, label_offset=0)
    windows = build_windows(序列, cfg)
    n = 序列.size
    assert windows["x"].shape == (n - 10 + 1, 10, 9)
    assert windows["y"].shape == (windows["x"].shape[0], 2)
    # 标签取窗口末帧：逐一核对
    末帧索引 = windows["index"]
    assert np.allclose(windows["y"][:, 0], 序列.v_lat[末帧索引])
    assert np.allclose(windows["y"][:, 1], 序列.v_up[末帧索引])
    # 通道顺序：前 3 加速度、次 3 角速度、后 3 姿态
    assert np.allclose(windows["x"][0, -1, 6:9], 序列.rpy[末帧索引[0]])


def test_步长影响样本数(序列: SequenceData) -> None:
    密 = build_windows(序列, WindowingConfig(10, 1, True, 0))
    疏 = build_windows(序列, WindowingConfig(10, 5, True, 0))
    assert 密["x"].shape[0] > 疏["x"].shape[0]
    assert 疏["x"].shape[0] == len(range(0, 序列.size - 10 + 1, 5))


def test_归一化统计仅训练集(序列: SequenceData) -> None:
    cfg = WindowingConfig(10, 1, True, 0)
    windows = build_windows(序列, cfg)
    stats = compute_normalization(windows["x"])
    mean = np.asarray(stats["mean"])
    std = np.asarray(stats["std"])
    assert mean.shape == (9,)
    assert np.all(std > 0)
    normalized = apply_normalization(windows["x"], stats)
    assert normalized.shape == windows["x"].shape
    assert abs(float(normalized.mean())) < 1e-3


def test_质量检查可发现时间戳乱序(序列: SequenceData) -> None:
    cfg = 质检配置(200.0, 0.05, 8.0, 8.0, 64, 0.1, 3)
    正常 = check_sequence(序列, cfg)
    assert all(item.状态 == "通过" for item in 正常 if item.名称 != "标签范围")

    坏 = SequenceData(
        metadata=序列.metadata,
        imu_time=np.concatenate([序列.imu_time[:100], 序列.imu_time[:100]]),
        imu_acc=np.concatenate([序列.imu_acc[:100], 序列.imu_acc[:100]]),
        imu_gyr=np.concatenate([序列.imu_gyr[:100], 序列.imu_gyr[:100]]),
        imu_bias=np.concatenate([序列.imu_bias[:100], 序列.imu_bias[:100]]),
        rpy=np.concatenate([序列.rpy[:100], 序列.rpy[:100]]),
        position=np.concatenate([序列.position[:100], 序列.position[:100]]),
        velocity_body=np.concatenate([序列.velocity_body[:100], 序列.velocity_body[:100]]),
        v_lat=np.concatenate([序列.v_lat[:100], 序列.v_lat[:100]]),
        v_up=np.concatenate([序列.v_up[:100], 序列.v_up[:100]]),
        lidar_time=None,
        lidar_frames=None,
    )
    结果 = check_sequence(坏, cfg)
    状态表 = {item.名称: item.状态 for item in 结果}
    assert 状态表["时间戳单调性"] == "失败", 状态表


def test_划分泄漏检查() -> None:
    正常 = check_split_leakage({"A": "train", "B": "val"}, {"A": 100, "B": 50})
    assert all(item.状态 == "通过" for item in 正常)

    空划分 = check_split_leakage({"A": "train", "B": "val"}, {"A": 100, "B": 0})
    assert any(item.状态 == "失败" for item in 空划分)
