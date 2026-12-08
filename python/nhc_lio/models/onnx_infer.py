# -*- coding: utf-8 -*-
"""NHC-Net ONNX 推理封装（Python 侧，供端到端实验使用）。

契约（与 C++ 侧一致）：
    输入 ``(B, 1, 10, 9)``，通道顺序 ``[ax, ay, az, wx, wy, wz, roll, pitch, yaw]``；
    归一化统计量必须显式传入（来自训练集 ``stats.json``）；
    输出 ``(B, 2)`` = ``[v_lat, v_up]``（m/s）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class OnnxPredictorConfig:
    """推理配置（全部显式）。"""

    model_path: Path
    input_name: str
    output_name: str
    window_size: int
    channels: int
    feature_mean: tuple[float, ...]
    feature_std: tuple[float, ...]


class NhcOnnxPredictor:
    """ONNX Runtime 推理器（CPU，单样本）。"""

    def __init__(self, config: OnnxPredictorConfig) -> None:
        import onnxruntime as ort

        if not Path(config.model_path).is_file():
            raise FileNotFoundError(f"NHC 模型不存在：{config.model_path}")
        self._config = config
        self._mean = np.asarray(config.feature_mean, dtype=np.float32)
        self._std = np.asarray(config.feature_std, dtype=np.float32)
        if self._mean.size != config.channels or self._std.size != config.channels:
            raise ValueError("归一化统计量维度必须等于通道数")
        if np.any(self._std <= 0):
            raise ValueError("归一化标准差必须为正")
        self._session = ort.InferenceSession(str(config.model_path), providers=["CPUExecutionProvider"])

    def predict(self, window: np.ndarray) -> tuple[float, float]:
        """``window``: (10, 9) 原始特征；返回 (v_lat, v_up)。"""
        x = np.asarray(window, dtype=np.float32)
        if x.shape != (self._config.window_size, self._config.channels):
            raise ValueError(f"输入窗口形状错误：{x.shape}，期望 {(self._config.window_size, self._config.channels)}")
        if not np.all(np.isfinite(x)):
            raise ValueError("输入窗口包含 NaN/Inf")
        normalized = (x - self._mean) / self._std
        tensor = normalized[None, None, :, :]
        out = self._session.run([self._config.output_name], {self._config.input_name: tensor})[0]
        v_lat, v_up = float(out[0, 0]), float(out[0, 1])
        if not (np.isfinite(v_lat) and np.isfinite(v_up)):
            raise RuntimeError("NHC 推理输出非有限值")
        return v_lat, v_up
