# -*- coding: utf-8 -*-
"""全中文绘图样式配置。

项目强约束：
    所有图表（标题、坐标轴标签、图例、色条、注释）必须为中文，
    Matplotlib 必须显式配置中文字体回退链 ``['Microsoft YaHei', 'SimHei', 'SimSun', 'DejaVu Sans']``
    并设置 ``axes.unicode_minus = False``，杜绝中文乱码方块与负号异常。

跨平台说明：
    Windows 通常具备 微软雅黑 / 黑体 / 宋体；WSL/Ubuntu 需额外安装 ``fonts-noto-cjk``，
    因此候选链中追加 ``Noto Sans CJK SC`` 与 ``Source Han Sans SC``，按安装情况自动降级。
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib
from matplotlib import font_manager

#: 默认候选字体（按优先级排序，最后一项为无中文覆盖时的兜底）
DEFAULT_CHINESE_FONTS: tuple[str, ...] = (
    "Microsoft YaHei",
    "SimHei",
    "SimSun",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "DejaVu Sans",
)


def available_chinese_fonts(candidates: Sequence[str] | None = None) -> list[str]:
    """返回本机已安装的候选字体，保持候选顺序。

    参数:
        candidates: 自定义候选链；为 ``None`` 时使用 :data:`DEFAULT_CHINESE_FONTS`。

    返回:
        已安装字体名列表；空列表表示本机没有任何可用中文字体。
    """
    已安装 = {字体.name for 字体 in font_manager.fontManager.ttflist}
    候选 = tuple(candidates) if candidates is not None else DEFAULT_CHINESE_FONTS
    return [名称 for 名称 in 候选 if 名称 in 已安装]


def configure_chinese_style(
    candidates: Sequence[str] | None = None,
    font_size: float = 10.0,
    dpi: int = 150,
) -> str:
    """配置全中文绘图样式，并返回实际生效的首选字体名。

    参数:
        candidates: 自定义字体候选链；``None`` 表示使用默认链。
        font_size: 基础字号（磅）。
        dpi: 画布与保存分辨率。

    返回:
        首个可用字体名称（用于日志记录与图表脚注）。

    异常:
        RuntimeError: 本机无任何可用中文字体时抛出，避免静默产出乱码图。
    """
    可用字体 = available_chinese_fonts(candidates)
    if not 可用字体:
        raise RuntimeError(
            "未找到可用中文字体，请安装 Microsoft YaHei / SimHei / Noto Sans CJK SC 之一后再出图"
        )

    首选字体 = 可用字体[0]
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": 可用字体,
            "axes.unicode_minus": False,
            "font.size": float(font_size),
            "axes.titlesize": float(font_size) + 2.0,
            "axes.labelsize": float(font_size),
            "xtick.labelsize": float(font_size) - 1.0,
            "ytick.labelsize": float(font_size) - 1.0,
            "legend.fontsize": float(font_size) - 1.0,
            "figure.dpi": int(dpi),
            "savefig.dpi": int(dpi),
            "savefig.bbox": "tight",
        }
    )
    return 首选字体
