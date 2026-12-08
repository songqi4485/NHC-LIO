# -*- coding: utf-8 -*-
"""数据接入子包。

规划内容（第二阶段实现）：

- 仿真多地形数据生成器（结构化道路、坡道、弯道、起伏地形）；
- 真实数据集适配器：KITTI（raw/odometry）、NCLT、UrbanLoco、自定义车载数据；
- 序列级划分（train/val/test 严格按完整行驶序列隔离，禁止跨序列切片）；
- IMU 去偏置与 $W=10$ 帧滑窗构造，输出形状 ``(N, 1, 10, 9)`` 的张量缓存；
- 速度标签对齐与质量掩码（静止段、GPS 失锁段）。

本阶段不包含任何实现，仅为工程骨架。
"""

from __future__ import annotations

__all__: list[str] = []
