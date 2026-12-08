# -*- coding: utf-8 -*-
"""训练子包。

规划内容（第三阶段实现）：

- 训练/验证循环，按完整序列划分评估，禁止跨序列数据泄漏；
- 学习率调度、早停、梯度裁剪、随机种子固定；
- 检查点保存（``checkpoints/``）与训练日志（``runs/run_<时间戳>/train_log.jsonl``）；
- 中文进度与指标打印。

本阶段不包含任何实现，仅为工程骨架。
"""

from __future__ import annotations

__all__: list[str] = []
