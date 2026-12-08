# -*- coding: utf-8 -*-
"""NHC-LIO 复现工程 Python 算法包。

模块划分（第一阶段仅建立骨架，算法在后续阶段实现）：

- ``data``          数据接入、序列划分、去偏置与 $W=10$ 滑窗构造
- ``models``        NHC-Net 网络定义与 ONNX 导出
- ``training``      训练循环、学习率调度、检查点与日志
- ``evaluation``    ATE/RPE、漂移与回环指标、统计表生成
- ``visualization`` 全中文图表（论文图 1~11 与扩展可视化）

设计约束：
    1. 所有可调参数由实验入口 ``scripts/run_experiment.py`` 的 ``main()`` 显式声明后传入；
    2. 本包不读取任何隐式默认值，也不依赖环境变量决定实验行为；
    3. 终端输出与图表均为中文。
"""

from __future__ import annotations

__version__ = "0.1.0"
__all__ = ["data", "models", "training", "evaluation", "visualization"]
