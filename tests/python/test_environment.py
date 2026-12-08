# -*- coding: utf-8 -*-
"""环境与工程骨架的最小冒烟测试（第一阶段）。

运行：
    python -m pytest tests/python/test_environment.py -v

设计原则：
    1. 依赖缺失时使用 skip，而不是伪造通过（明确记录阻塞原因）。
    2. 只读，不产生任何实验数据。
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

项目根 = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- 工程骨架


def test_项目目录结构完整() -> None:
    """第一阶段要求的目录必须存在。"""
    必需目录 = [
        "docs/paper",
        "docs/design",
        "docs/environment",
        "docs/experiments",
        "docs/development",
        "docs/data",
        "ros2_ws/src/lio_sam",
        "ros2_ws/src/nhc_lio_interfaces",
        "ros2_ws/src/nhc_lio_runtime",
        "python/nhc_lio/data",
        "python/nhc_lio/models",
        "python/nhc_lio/training",
        "python/nhc_lio/evaluation",
        "python/nhc_lio/visualization",
        "scripts",
        "environment/ros2",
        "environment/docker",
        "environment/python",
        "data/raw",
        "data/processed",
        "data/interim",
        "checkpoints",
        "tests/python",
        "tests/cpp",
        "tests/integration",
        "runs",
        "results/figures/论文图复现",
        "results/figures/轨迹对比",
        "results/figures/误差分析",
        "results/figures/点云地图",
        "results/tables",
        "results/trajectories",
        "results/maps",
        "results/reports",
    ]
    缺失 = [d for d in 必需目录 if not (项目根 / d).is_dir()]
    assert not 缺失, f"缺少目录：{缺失}"


def test_Git规范文件存在() -> None:
    for rel in (".gitignore", ".gitattributes", ".gitmessage", ".githooks/commit-msg", "README.md"):
        assert (项目根 / rel).is_file(), f"缺少 {rel}"


def test_钩子与模板已配置() -> None:
    def 读取(key: str) -> str:
        proc = subprocess.run(
            ["git", "-C", str(项目根), "config", "--get", key],
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.stdout.strip()

    assert 读取("core.hooksPath") == ".githooks"
    assert 读取("commit.template") == ".gitmessage"


def test_上游快照版本固定且校验通过() -> None:
    """LIO-SAM 快照必须与 UPSTREAM_FILES.sha256 完全一致。"""
    清单 = 项目根 / "third_party" / "UPSTREAM_FILES.sha256"
    assert 清单.is_file(), "缺少上游校验清单"

    上游 = 项目根 / "ros2_ws" / "src" / "lio_sam"
    不一致: list[str] = []
    行数 = 0
    for line in 清单.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        行数 += 1
        期望, rel = line.split("  ", 1)
        文件 = 上游 / rel
        if not 文件.is_file():
            不一致.append(f"缺失 {rel}")
            continue
        实际 = hashlib.sha256(文件.read_bytes()).hexdigest()
        if 实际 != 期望:
            不一致.append(f"校验不符 {rel}")

    assert 行数 >= 34, f"清单条目过少：{行数}"
    assert not 不一致, f"上游快照被修改：{不一致[:5]}"


# ---------------------------------------------------------------- Python 环境


def test_Python版本满足要求() -> None:
    assert sys.version_info >= (3, 10), f"当前 Python {sys.version} 过低（需 >= 3.10）"


def test_NumPy基本运算() -> None:
    numpy = pytest.importorskip("numpy", reason="未安装 numpy")
    矩阵 = numpy.array([[1.0, 2.0], [3.0, 4.0]])
    逆 = numpy.linalg.inv(矩阵)
    numpy.testing.assert_allclose(矩阵 @ 逆, numpy.eye(2), atol=1e-12)


def test_PyTorch可用性与CUDA() -> None:
    torch = pytest.importorskip("torch", reason="未安装 PyTorch")
    张量 = torch.ones((2, 3))
    assert 张量.sum().item() == 6.0
    if torch.cuda.is_available():
        assert torch.cuda.device_count() >= 1
        设备张量 = 张量.to("cuda")
        assert 设备张量.device.type == "cuda"
    else:
        pytest.skip("CUDA 不可用（CPU 模式可训练，但需在报告中记录）")


def test_Matplotlib中文字体可用() -> None:
    matplotlib = pytest.importorskip("matplotlib", reason="未安装 matplotlib")
    from matplotlib import font_manager

    matplotlib.use("Agg")
    已安装 = {f.name for f in font_manager.fontManager.ttflist}
    候选 = ["Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC"]
    可用 = [name for name in 候选 if name in 已安装]
    assert 可用, f"未找到任何中文字体，候选={候选}"


# ---------------------------------------------------------------- ROS 2 / C++


def test_ROS2环境() -> None:
    import shutil

    if shutil.which("ros2") is None:
        pytest.skip("未检测到 ROS 2（阻塞项，见 docs/environment/最终开发环境方案.md）")
    proc = subprocess.run(["ros2", "pkg", "list"], capture_output=True, text=True, check=False)
    assert proc.returncode == 0
    assert "rclcpp" in proc.stdout


def test_Cpp编译工具链() -> None:
    import shutil

    if shutil.which("cmake") is None:
        pytest.skip("未检测到 CMake")
    proc = subprocess.run(["cmake", "--version"], capture_output=True, text=True, check=False)
    assert proc.returncode == 0
    assert "cmake version" in proc.stdout

    if shutil.which("g++") is None and shutil.which("cl") is None:
        pytest.skip("未检测到 C++ 编译器（Windows 侧缺 MSVC，MinGW 6.3 不满足要求）")
