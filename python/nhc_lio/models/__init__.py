# -*- coding: utf-8 -*-
"""NHC-Net 模型子包。

规划内容（第三阶段实现）：

- 网络结构：``(B, 1, 10, 9)`` → Conv2d(1→32, 1×1) → Conv2d(32→64, 3×3) → Conv2d(64→128, 2×2)
  → Flatten → Linear(100) → Linear(50) → Linear(2)，输出体坐标系速度 ``(v_lat, v_up)``；
- 损失函数 MSE，优化器 Adam（初始学习率 0.005，动态调度）；
- ONNX 导出（固定 opset）与 PyTorch ↔ ONNX Runtime 数值一致性校验。

本阶段不包含任何实现，仅为工程骨架。
"""

from __future__ import annotations

__all__: list[str] = []
