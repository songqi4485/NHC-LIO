# -*- coding: utf-8 -*-
"""图表生成冒烟测试（阶段 8）：验证结构图可渲染、中文无缺字、PNG/PDF 均落盘。"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pytest

项目根 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(项目根 / "python"))

pytest.importorskip("matplotlib")
import matplotlib  # noqa: E402

matplotlib.use("Agg")  # 无显示环境下强制非交互后端，避免 Tk 报错

from nhc_lio.visualization import paper_figures as pf  # noqa: E402

信息 = pf.图注信息(数据来源="单元测试（非实验数据）", 实验编号="TEST-001", git_sha="0" * 40)


def test_因子图可渲染且无缺字(tmp_path: Path) -> None:
    with warnings.catch_warnings(record=True) as 告警:
        warnings.simplefilter("always")
        产物 = pf.fig3_因子图(tmp_path, 信息)
    缺字 = [str(w.message) for w in 告警 if "missing from font" in str(w.message)]
    assert not 缺字, f"存在缺字告警：{缺字}"
    assert len(产物) == 2
    for p in 产物:
        assert p.is_file() and p.stat().st_size > 5_000


def test_未测试图明确标注(tmp_path: Path) -> None:
    产物 = pf.fig11_回环说明(tmp_path, 信息)
    assert len(产物) == 2
    assert all(p.is_file() for p in 产物)
    # 文件名即声明「未测试」，防止被误当作实验结果
    assert "未测试" in 产物[0].name


def test_图注包含来源信息(tmp_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    pf._footer(fig, 信息)
    文本 = [t.get_text() for t in fig.texts]
    assert any("数据来源" in t and "TEST-001" in t for t in 文本)
    plt.close(fig)
