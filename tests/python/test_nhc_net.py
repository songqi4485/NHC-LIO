# -*- coding: utf-8 -*-
"""NHC-Net 单元测试（阶段 5）：结构、前向、损失、保存/加载、ONNX 一致性与延迟。

本文件只验证**工程链路与数值正确性**，不评估模型精度（精度见训练产出的 metrics）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

项目根 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(项目根 / "python"))

torch = pytest.importorskip("torch", reason="未安装 PyTorch")

from nhc_lio.models.nhc_net import NHCNet, NHCNetConfig, count_parameters  # noqa: E402
from nhc_lio.models.onnx_export import (  # noqa: E402
    export_onnx,
    file_sha256,
    measure_latency,
    verify_consistency,
)


def _配置() -> NHCNetConfig:
    return NHCNetConfig(
        window_size=10,
        channels=9,
        conv_channels=(32, 64, 128),
        conv_kernels=(1, 3, 2),
        conv_paddings=(0, 1, 0),
        fc_dims=(100, 50),
        output_dim=2,
        dropout=0.2,
    )


def test_前向形状与参数量() -> None:
    模型 = NHCNet(_配置())
    x = torch.zeros(4, 1, 10, 9)
    y = 模型(x)
    assert y.shape == (4, 2)
    # 展平维度按 padding 推导：10×9 → 10×9 → 10×9 → 9×8 → 128*9*8 = 9216
    assert 模型.flatten_dim == 128 * 9 * 8
    assert count_parameters(模型) > 900_000, "参数量异常偏少"


def test_支持三维输入() -> None:
    模型 = NHCNet(_配置())
    y = 模型(torch.zeros(2, 10, 9))
    assert y.shape == (2, 2)


def test_非法输入形状报错() -> None:
    模型 = NHCNet(_配置())
    with pytest.raises(ValueError):
        模型(torch.zeros(1, 1, 8, 9))


def test_损失可反向传播() -> None:
    模型 = NHCNet(_配置())
    x = torch.randn(8, 1, 10, 9)
    y = torch.randn(8, 2)
    loss = torch.nn.MSELoss()(模型(x), y)
    loss.backward()
    梯度非空 = any(p.grad is not None and torch.isfinite(p.grad).all() for p in 模型.parameters())
    assert 梯度非空


def test_保存与加载一致(tmp_path: Path) -> None:
    from dataclasses import asdict
    import json

    模型 = NHCNet(_配置())
    path = tmp_path / "ckpt.pt"
    torch.save({"model": 模型.state_dict(), "config": json.loads(json.dumps(asdict(_配置())))}, path)
    新模型 = NHCNet(_配置())
    新模型.load_state_dict(torch.load(path, map_location="cpu")["model"])
    x = torch.randn(2, 1, 10, 9)
    模型.eval()
    新模型.eval()
    with torch.no_grad():
        assert torch.allclose(模型(x), 新模型(x), atol=1e-6)


def test_ONNX导出与数值一致性(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    模型 = NHCNet(_配置()).eval()
    路径 = export_onnx(模型, 10, 9, tmp_path / "nhc.onnx", 17, "imu_window", "v_lat_vup", True)
    assert 路径.is_file() and 路径.stat().st_size > 100_000
    assert len(file_sha256(路径)) == 64

    样本 = np.random.default_rng(0).random((16, 10, 9), dtype=np.float32)
    误差 = verify_consistency(模型, 路径, 样本, "imu_window", "v_lat_vup")
    assert 误差 < 1e-5, f"PyTorch 与 ONNX Runtime 不一致：{误差:.3e}"


def test_推理延迟可测量(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    模型 = NHCNet(_配置()).eval()
    路径 = export_onnx(模型, 10, 9, tmp_path / "lat.onnx", 17, "imu_window", "v_lat_vup", True)
    样本 = np.zeros((1, 10, 9), dtype=np.float32)
    中位, p95 = measure_latency(路径, 样本, "imu_window", "v_lat_vup", 5, 30)
    assert 0.0 < 中位 < 50.0
    assert p95 >= 中位
