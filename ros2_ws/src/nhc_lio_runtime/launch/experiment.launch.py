# -*- coding: utf-8 -*-
"""NHC-LIO 实验启动文件（第一阶段骨架）。

纪律：
    1. 本文件只负责「启动节点 + 传递参数路径」，**不设置任何参数默认值**；
    2. ``params_file`` 必须由调用方显式提供，其内容由 ``scripts/run_experiment.py`` 的
       ``main()`` 生成（单一路径：main() → params_resolved.yaml → launch → 节点）；
    3. 禁止在此文件内新增第二套实验参数。
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    """构造启动描述：仅一个必填参数 + 一个运行时节点。"""
    params_file = LaunchConfiguration("params_file")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                description="实验参数文件（必填，由 scripts/run_experiment.py 的 main() 生成，无默认值）",
            ),
            Node(
                package="nhc_lio_runtime",
                executable="nhc_runtime_node",
                name="nhc_lio_runtime",
                parameters=[params_file],
                output="screen",
            ),
        ]
    )
