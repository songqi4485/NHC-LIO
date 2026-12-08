# -*- coding: utf-8 -*-
"""ONNX 导出、校验与推理延迟测量（阶段 5）。

职责：
    1. 以静态形状导出（输入 ``(1,1,10,9)``，输出 ``(1,2)``），便于 C++ 侧零拷贝构造；
    2. 用 ``onnx.checker`` 做模型合法性校验；
    3. 在 ONNX Runtime 上复算并与 PyTorch 结果逐元素比对（数值一致性）；
    4. 统计推理延迟（多次热身后取中位数与 P95），并给出模型 SHA-256。
"""

from __future__ import annotations

import hashlib
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class 导出结果:
    """导出产物摘要。"""

    路径: Path
    sha256: str
    文件大小_字节: int
    输入名: str
    输出名: str
    opset: int
    pytorch_ort_最大绝对误差: float
    推理延迟_中位_ms: float
    推理延迟_p95_ms: float


def export_onnx(
    model: torch.nn.Module,
    window_size: int,
    channels: int,
    output_path: Path,
    opset: int,
    input_name: str,
    output_name: str,
    dynamic_batch: bool,
) -> Path:
    """导出 ONNX（批维可动态，空间形状固定为 10×9）。"""
    import onnx  # 延迟导入，避免无 onnx 环境时影响其他模块

    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    dummy = torch.zeros(1, 1, window_size, channels, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        input_names=[input_name],
        output_names=[output_name],
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
        dynamic_axes=(
            {input_name: {0: "batch"}, output_name: {0: "batch"}} if dynamic_batch else None
        ),
    )
    onnx.checker.check_model(str(output_path))
    return output_path


def verify_consistency(
    model: torch.nn.Module,
    onnx_path: Path,
    samples: np.ndarray,
    input_name: str,
    output_name: str,
) -> float:
    """比较 PyTorch 与 ONNX Runtime 的前向输出，返回最大绝对误差。"""
    import onnxruntime as ort

    model.eval()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x = samples.astype(np.float32)
    if x.ndim == 3:
        x = x[:, None, :, :]
    with torch.no_grad():
        torch_out = model(torch.from_numpy(x)).numpy()
    ort_out = session.run([output_name], {input_name: x})[0]
    return float(np.max(np.abs(torch_out - ort_out)))


def measure_latency(
    onnx_path: Path,
    sample: np.ndarray,
    input_name: str,
    output_name: str,
    warmup: int,
    repeats: int,
) -> tuple[float, float]:
    """测量 ONNX Runtime 单次推理延迟（ms），返回 (中位数, P95)。"""
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x = sample.astype(np.float32)
    if x.ndim == 2:            # (10, 9) → (1, 1, 10, 9)
        x = x[None, None, :, :]
    elif x.ndim == 3:          # (B, 10, 9) → (B, 1, 10, 9)
        x = x[:, None, :, :]
    elif x.ndim != 4:
        raise ValueError(f"推理样本形状非法：{x.shape}，应为 (10,9) / (B,10,9) / (B,1,10,9)")

    for _ in range(warmup):
        session.run([output_name], {input_name: x})

    耗时: list[float] = []
    for _ in range(repeats):
        开始 = time.perf_counter()
        session.run([output_name], {input_name: x})
        耗时.append((time.perf_counter() - 开始) * 1e3)
    耗时排序 = sorted(耗时)
    p95 = 耗时排序[min(len(耗时排序) - 1, int(0.95 * len(耗时排序)))]
    return float(statistics.median(耗时)), float(p95)


def file_sha256(path: Path) -> str:
    """计算文件 SHA-256。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
