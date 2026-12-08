# -*- coding: utf-8 -*-
"""NHC-Net 模型子包：网络结构、ONNX 导出与一致性校验。

结构（论文 Fig. 2）：``(B,1,10,9)`` → Conv 32/64/128（核 1×1、3×3、2×2，BN+ReLU）
→ FC 100/50/2（Dropout 0.2），输出体坐标系速度 ``(v_lat, v_up)``。
"""

from __future__ import annotations

from .nhc_net import NHCNet, NHCNetConfig, count_parameters
from .onnx_export import (
    导出结果,
    export_onnx,
    file_sha256,
    measure_latency,
    verify_consistency,
)

__all__ = [
    "NHCNet",
    "NHCNetConfig",
    "count_parameters",
    "export_onnx",
    "file_sha256",
    "measure_latency",
    "verify_consistency",
    "导出结果",
]
