# -*- coding: utf-8 -*-
"""训练子包：NHC-Net 训练、验证与检查点管理。

入口：``python/nhc_lio/training/train_nhc_net.py``（``main()`` 中显式配置全部训练参数）。
产物：``checkpoints/``（权重，不入库）、``runs/<实验编号>/``（指标与历史，轻量元数据入库）。
"""

from __future__ import annotations

__all__: list[str] = []
