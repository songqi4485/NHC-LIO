#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""数据集构建入口（阶段 4）：仿真数据 → 序列级划分 → 10×9 滑窗 → 质检 → 落盘。

用法：
    python scripts/build_dataset.py
    python scripts/build_dataset.py --sim-root data/raw/simulation/sim_20261208_215334

纪律：
    1. 所有参数在 ``main()`` 中显式设置（数据根目录、划分、窗口、阈值、输出）；
    2. 划分以**完整序列**为单位，禁止先切窗再随机划分（防泄漏）；
    3. 归一化统计量只由训练集计算，并保存到 ``stats.json`` 供 C++ 侧一致使用。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

项目根 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(项目根 / "python"))

from nhc_lio.data.adapters import SimulationAdapter  # noqa: E402
from nhc_lio.data.dataset import DatasetConfig, build_dataset  # noqa: E402
from nhc_lio.data.quality import 质检配置  # noqa: E402
from nhc_lio.data.windowing import WindowingConfig  # noqa: E402


def _git_sha() -> str:
    try:
        输出 = subprocess.run(
            ["git", "-C", str(项目根), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        return 输出.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def main() -> int:
    # ===================== 数据集构建配置（唯一参数源） =====================
    数据版本 = "sim-v1"
    # 默认取 data/raw/simulation 下**最新的**采集批次（按目录名排序），可用 --sim-root 覆盖
    仿真批次目录 = 项目根 / "data" / "raw" / "simulation"
    候选批次 = sorted([p for p in 仿真批次目录.glob("sim_*") if p.is_dir()]) if 仿真批次目录.is_dir() else []
    if not 候选批次:
        print(f"错误：{仿真批次目录} 下没有任何采集批次，请先运行 scripts/run_simulation.py", file=sys.stderr)
        return 2
    仿真根目录 = 候选批次[-1]
    输出根目录 = 项目根 / "data" / "processed"
    数据集名称 = "sim_v1_w10"
    窗口大小 = 10
    滑动步长 = 1
    去偏置 = True
    标签偏移 = 0
    随机种子 = 20261208
    # 序列级划分：按地形整条分配，绝不按窗口随机切分
    划分表 = {
        "SIM-flat-20261208": "train",
        "SIM-slope-20261208": "train",
        "SIM-cross_slope-20261208": "train",
        "SIM-speed_bump-20261208": "val",
        "SIM-rough-20261208": "test",
        "SIM-low_friction-20261208": "test",
    }
    质检参数 = 质检配置(
        expected_imu_rate_hz=200.0,
        rate_tolerance_ratio=0.05,
        max_abs_v_lat=8.0,
        max_abs_v_up=8.0,
        lidar_scans_expected=64,
        lidar_period_s=0.1,
        lidar_sample_frames=5,
    )
    # =====================================================================

    parser = argparse.ArgumentParser(description="NHC-LIO 数据集构建（阶段 4）")
    parser.add_argument("--sim-root", type=Path, default=仿真根目录, help="仿真数据根目录")
    parser.add_argument("--output", type=Path, default=输出根目录, help="数据集输出根目录")
    parser.add_argument("--name", default=数据集名称, help="数据集名称")
    args = parser.parse_args()

    git_sha = _git_sha()
    adapter = SimulationAdapter(root=args.sim_root, git_sha=git_sha, data_version=数据版本)

    print("=" * 78)
    print("NHC-LIO 数据集构建（仿真数据 → 滑窗样本）")
    print("=" * 78)
    print(f"仿真数据根目录 : {args.sim_root}")
    print(f"输出目录       : {args.output / args.name}")
    print(f"窗口大小/步长  : {窗口大小} / {滑动步长}（标签取窗口末帧）")
    print(f"去偏置         : {去偏置}")
    print(f"Git SHA        : {git_sha[:12]}")
    print(f"划分           : " + "，".join(f"{k}→{v}" for k, v in 划分表.items()))
    print("-" * 78)

    config = DatasetConfig(
        output_dir=args.output,
        dataset_name=args.name,
        windowing=WindowingConfig(
            window_size=窗口大小,
            stride=滑动步长,
            use_bias_correction=去偏置,
            label_offset=标签偏移,
        ),
        split_map=划分表,
        git_sha=git_sha,
        data_version=数据版本,
        seed=随机种子,
    )
    summary = build_dataset(adapter, config, 质检参数, verbose=True)

    print("-" * 78)
    print(f"样本量         : 训练 {summary['counts']['train']}，验证 {summary['counts']['val']}，测试 {summary['counts']['test']}")
    print(f"质检           : {summary['quality_total'] - summary['quality_failed']}/{summary['quality_total']} 通过，失败 {summary['quality_failed']}")
    print(f"数据集目录     : {summary['dataset_dir']}")
    print(f"完成时间       : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # 质检结果回显（中文）
    quality_path = Path(summary["dataset_dir"]) / "quality.json"
    rows = json.loads(quality_path.read_text(encoding="utf-8"))
    print("-" * 78)
    print(f"{'检查项':<22}{'状态':<8}详情")
    for row in rows:
        print(f"{row['名称']:<22}{row['状态']:<8}{row['详情']}")
    print("-" * 78)
    print("说明：数据为物理仿真，非 KITTI 真实数据；划分按完整序列隔离，无窗口级泄漏。")
    return 0 if summary["quality_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
