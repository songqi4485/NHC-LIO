# -*- coding: utf-8 -*-
"""工程骨架冒烟测试（第一阶段验收项「Python 和 C++ 工程骨架完成」）。

覆盖：
    1. Python 包与子包可导入；
    2. 全中文绘图样式可配置，且中文渲染不出现缺字告警；
    3. ROS 2 接口包（package.xml / CMakeLists.txt / msg）结构可解析、字段齐全；
    4. 运行时包（package.xml / CMakeLists.txt / 节点源码 / launch）结构完整，
       且 launch 不提供参数默认值（保证 main() 是唯一参数源）。

说明：本机尚无 ROS 2 环境，因此这里只做**静态结构校验**，不做 colcon 编译；
编译验证在环境补齐后由第二阶段执行（见 docs/environment/最终开发环境方案.md）。
"""

from __future__ import annotations

import py_compile
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import pytest

项目根 = Path(__file__).resolve().parents[2]
接口包 = 项目根 / "ros2_ws" / "src" / "nhc_lio_interfaces"
运行时包 = 项目根 / "ros2_ws" / "src" / "nhc_lio_runtime"
Python包 = 项目根 / "python" / "nhc_lio"


def test_Python包可导入() -> None:
    """python/nhc_lio 及其五个子包必须可正常导入。"""
    import sys

    sys.path.insert(0, str(项目根 / "python"))
    try:
        import nhc_lio  # noqa: F401
        from nhc_lio import data, evaluation, models, training, visualization  # noqa: F401
    finally:
        sys.path.pop(0)

    assert nhc_lio.__version__ == "0.1.0"


def test_绘图样式模块可配置且中文不缺字() -> None:
    """configure_chinese_style 必须能选中中文字体，且渲染中文无缺字告警。"""
    import sys

    sys.path.insert(0, str(项目根 / "python"))
    try:
        import warnings

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from nhc_lio.visualization.style import (
            available_chinese_fonts,
            configure_chinese_style,
        )

        字体 = configure_chinese_style()
        assert 字体 in available_chinese_fonts()
        assert not matplotlib.rcParams["axes.unicode_minus"], "负号必须使用 ASCII 减号"

        with warnings.catch_warnings(record=True) as 告警:
            warnings.simplefilter("always")
            图, 轴 = plt.subplots(figsize=(3.0, 2.0))
            轴.set_title("轨迹对比：NHC-LIO 与基线")
            轴.set_xlabel("东向位移（米）")
            轴.set_ylabel("高程（米）")
            轴.plot([0.0, 1.0], [0.0, -1.0], label="自适应 NHC")
            轴.legend()
            图.canvas.draw()
            plt.close(图)

        缺字 = [str(w.message) for w in 告警 if "missing from font" in str(w.message)]
        assert not 缺字, f"检测到中文字体缺字：{缺字}"
    finally:
        sys.path.pop(0)


def test_接口包结构完整() -> None:
    """rosidl 接口包必须具备 package.xml、CMakeLists.txt 与消息定义。"""
    for 文件名 in ("package.xml", "CMakeLists.txt", "msg/NhcObservation.msg"):
        assert (接口包 / 文件名).is_file(), f"接口包缺少 {文件名}"

    根 = ElementTree.parse(接口包 / "package.xml").getroot()
    assert 根.tag == "package"
    assert 根.findtext("name") == "nhc_lio_interfaces"
    assert 根.findtext("license") == "BSD-3-Clause"
    assert 根.find("member_of_group") is not None, "缺少 member_of_group（rosidl 接口包必需）"

    CMake = (接口包 / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "rosidl_generate_interfaces" in CMake
    assert "msg/NhcObservation.msg" in CMake
    assert "ament_package()" in CMake


def test_消息字段齐全() -> None:
    """NhcObservation 必须包含 NHC 因子所需的全部字段。"""
    文本 = (接口包 / "msg" / "NhcObservation.msg").read_text(encoding="utf-8")
    字段 = [
        line.split()[1]
        for line in 文本.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    必需 = {
        "header",
        "keyframe_index",
        "v_lat",
        "v_up",
        "sigma_lat",
        "sigma_up",
        "confidence",
        "inference_ms",
        "window_valid",
    }
    assert 必需 <= set(字段), f"消息缺少字段：{必需 - set(字段)}"


def test_运行时包结构完整() -> None:
    """运行时包必须具备构建脚本、节点源码与 launch 文件。"""
    for 文件名 in (
        "package.xml",
        "CMakeLists.txt",
        "src/nhc_runtime_node.cpp",
        "launch/experiment.launch.py",
    ):
        assert (运行时包 / 文件名).is_file(), f"运行时包缺少 {文件名}"

    根 = ElementTree.parse(运行时包 / "package.xml").getroot()
    assert 根.findtext("name") == "nhc_lio_runtime"
    assert 根.findtext("license") == "BSD-3-Clause"

    依赖 = {节点.text for 节点 in 根.findall("depend")}
    assert {"rclcpp", "nhc_lio_interfaces"} <= 依赖

    CMake = (运行时包 / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "add_executable(nhc_runtime_node" in CMake
    assert "install(TARGETS nhc_runtime_node" in CMake
    assert "ament_package()" in CMake

    源码 = (运行时包 / "src" / "nhc_runtime_node.cpp").read_text(encoding="utf-8")
    assert "nhc_lio_interfaces/msg/nhc_observation.hpp" in 源码
    assert "declare_parameter<int>(\"nhc_window_size\")" in 源码, "参数必须无默认值声明"

    # 仅做语法编译校验，字节码写入临时文件，避免污染源码目录
    import tempfile

    with tempfile.TemporaryDirectory() as 临时目录:
        py_compile.compile(
            str(运行时包 / "launch" / "experiment.launch.py"),
            cfile=str(Path(临时目录) / "experiment.launch.pyc"),
            doraise=True,
        )


def test_launch不提供参数默认值() -> None:
    """launch 必须把 params_file 声明为必填项，杜绝第二套默认参数。"""
    文本 = (运行时包 / "launch" / "experiment.launch.py").read_text(encoding="utf-8")
    片段 = 文本.split("DeclareLaunchArgument(", 1)[1].split(")", 1)[0]
    assert "default_value" not in 片段, "launch 不得为 params_file 提供默认值"
