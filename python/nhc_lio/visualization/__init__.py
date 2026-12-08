# -*- coding: utf-8 -*-
"""可视化子包。

规划内容（第五阶段实现）：

- 论文图 1~11 复现（``results/figures/论文图复现/``）；
- 轨迹对比、误差分析、点云地图渲染（Open3D）；
- 扩展图：高程时序漂移、3D 轨迹、自适应噪声演化、空间误差热力图、IMU 零偏收敛、推理耗时分布。

统一约束见 :mod:`nhc_lio.visualization.style`：中文字体回退链 + ``axes.unicode_minus = False``。
"""

from __future__ import annotations

from .style import DEFAULT_CHINESE_FONTS, available_chinese_fonts, configure_chinese_style

__all__ = ["DEFAULT_CHINESE_FONTS", "available_chinese_fonts", "configure_chinese_style"]
