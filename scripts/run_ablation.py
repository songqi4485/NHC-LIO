#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 7 消融与敏感性实验（ABL-001 / ABL-002）。

覆盖：
    1. 约束轴消融：仅横向 / 仅垂向 / 横+垂（同一 NHC-Net 观测与自适应噪声）；
    2. 噪声尺度敏感性：固定噪声 0.02 / 0.05 / 0.10 / 0.20 m/s；
    3. 自适应尺度敏感性：S_Y = 0.5 / 1.0 / 2.0。

诚实边界：前端为「真值相对位姿 + 噪声」的模拟里程计，数据为物理仿真，非 KITTI、非 LIO-SAM 实测。

用法：
    python scripts/run_ablation.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

项目根 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(项目根 / "python"))

from nhc_lio.data.adapters import SimulationAdapter  # noqa: E402
from nhc_lio.factors.adaptive_noise import NhcNoiseConfig  # noqa: E402
from nhc_lio.models.onnx_infer import NhcOnnxPredictor, OnnxPredictorConfig  # noqa: E402
from nhc_lio.pipeline.e2e import (  # noqa: E402
    PipelineConfig,
    build_keyframes,
    prepare_odometry,
    run_variant,
    truth_trajectory,
)
from nhc_lio.pipeline.lidar_odometry import IcpConfig  # noqa: E402


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(项目根), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        )
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def main() -> int:
    # ===================== 消融实验配置（唯一参数源） =====================
    实验编号 = "ABL-001"
    数据集目录 = 项目根 / "data" / "processed" / "sim_v1_w10"
    仿真批次 = 项目根 / "data" / "raw" / "simulation"
    模型路径 = 项目根 / "checkpoints" / "nhc_net_full.onnx"
    序列列表 = ["SIM-rough-20261208", "SIM-low_friction-20261208"]
    关键帧步长 = 1
    输入窗口 = 10
    ICP配置 = IcpConfig(voxel_size=0.8, max_iterations=25, max_correspondence=1.0,
                        min_inliers=200, convergence=1e-4)
    里程计噪声 = {"sigma_trans": 0.08, "sigma_rot": 0.02, "sigma_scale": 2.0}
    里程计注入 = {"平移_m": 0.06, "旋转_rad": 0.002}
    姿态先验 = {"启用": True, "来源": "gyro", "标准差_rad": 0.02}
    求解器 = {"max_iterations": 12, "damping": 1e-6, "tolerance": 1e-8, "fd_epsilon": 1e-6}

    # 基准噪声配置
    基准噪声 = NhcNoiseConfig(sigma_min=0.05, sigma_max=1.0, scale_y=1.0,
                            fixed_sigma_lat=0.05, fixed_sigma_up=0.05)

    # 消融条目：(名称, 方案, 约束轴, 覆盖噪声配置)
    消融表 = [
        ("基线_无NHC", "base", "both", None),
        ("仅横向_net自适应", "nhc_iii", "lat", None),
        ("仅垂向_net自适应", "nhc_iii", "up", None),
        ("横+垂_net自适应", "nhc_iii", "both", None),
        ("零速度_自适应S_Y_1.0", "nhc_i_adaptive", "both", None),
        ("固定噪声_0.02", "nhc_ii", "both", replace(基准噪声, fixed_sigma_lat=0.02, fixed_sigma_up=0.02)),
        ("固定噪声_0.05", "nhc_ii", "both", replace(基准噪声, fixed_sigma_lat=0.05, fixed_sigma_up=0.05)),
        ("固定噪声_0.10", "nhc_ii", "both", replace(基准噪声, fixed_sigma_lat=0.10, fixed_sigma_up=0.10)),
        ("固定噪声_0.20", "nhc_ii", "both", replace(基准噪声, fixed_sigma_lat=0.20, fixed_sigma_up=0.20)),
        ("自适应S_Y_0.5", "nhc_iii", "both", replace(基准噪声, scale_y=0.5)),
        ("自适应S_Y_2.0", "nhc_iii", "both", replace(基准噪声, scale_y=2.0)),
        ("零速度_自适应S_Y_2.0", "nhc_i_adaptive", "both", replace(基准噪声, scale_y=2.0)),
        ("区间真值观测对照", "oracle", "both", None),
    ]
    运行根目录 = 项目根 / "runs"
    随机种子 = 20261208
    # ===================================================================

    parser = argparse.ArgumentParser(description="NHC-LIO 消融与敏感性实验（阶段 7）")
    parser.add_argument("--out", type=Path, default=None, help="输出目录")
    args = parser.parse_args()

    时间戳 = datetime.now().strftime("%Y%m%d_%H%M%S")
    运行目录 = args.out or (运行根目录 / f"{实验编号}_{时间戳}")
    运行目录.mkdir(parents=True, exist_ok=True)

    批次 = sorted([p for p in 仿真批次.glob("sim_*") if p.is_dir()])
    adapter = SimulationAdapter(root=批次[-1], git_sha=_git_sha(), data_version="sim-v1")
    stats = json.loads((数据集目录 / "stats.json").read_text(encoding="utf-8"))
    predictor = NhcOnnxPredictor(
        OnnxPredictorConfig(
            model_path=模型路径, input_name="imu_window", output_name="v_lat_vup",
            window_size=输入窗口, channels=9,
            feature_mean=tuple(stats["mean"]), feature_std=tuple(stats["std"]),
        )
    )

    print("=" * 92)
    print("NHC-LIO 消融与敏感性实验（阶段 7 · ABL-001/ABL-002）")
    print("=" * 92)
    print(f"序列     : {'，'.join(序列列表)}")
    print(f"条目数   : {len(消融表)}（约束轴 3 + 固定噪声 4 + 自适应尺度 2 + 基线/Oracle）")
    print(f"数据     : 物理仿真（非 KITTI）；前端：模拟里程计（非 LIO-SAM）")
    print(f"输出目录 : {运行目录}")
    print("-" * 92)

    结果: list[dict] = []
    总开始 = time.perf_counter()

    for 序列ID in 序列列表:
        sequence = adapter.load_sequence(序列ID)
        base_config = PipelineConfig(
            icp=ICP配置, frame_stride=关键帧步长, imu_window=输入窗口,
            odom_sigma_trans=里程计噪声["sigma_trans"], odom_sigma_rot=里程计噪声["sigma_rot"],
            odom_sigma_scale=里程计噪声["sigma_scale"], prior_sigma=(1e-6,) * 6,
            noise=基准噪声, max_iterations=求解器["max_iterations"], damping=求解器["damping"],
            tolerance=求解器["tolerance"], fd_epsilon=求解器["fd_epsilon"], nc_initial_guess=True,
            odometry_source="truth_noise", odom_noise_trans=里程计注入["平移_m"],
            odom_noise_rot=里程计注入["旋转_rad"], random_seed=随机种子,
            attitude_sigma=姿态先验["标准差_rad"], use_attitude_prior=姿态先验["启用"],
            attitude_source=姿态先验["来源"], nhc_axes="both",
        )
        keyframes = build_keyframes(sequence, base_config)
        truth = truth_trajectory(sequence, keyframes)
        prepared = prepare_odometry(keyframes, base_config, sequence,
                                    np.einsum("ij,njk->nik", np.linalg.inv(truth[0]), truth))
        print(f"■ {序列ID}（关键帧 {len(keyframes)}）")

        for 名称, 方案, 轴, 噪声覆盖 in 消融表:
            config = replace(
                base_config,
                nhc_axes=轴,
                noise=噪声覆盖 if 噪声覆盖 is not None else 基准噪声,
            )
            结果_ = run_variant(sequence, keyframes, 方案, config, predictor, truth, prepared=prepared)
            m = 结果_["metrics"]
            结果.append(
                {
                    "sequence": 序列ID, "条目": 名称, "variant": 方案, "axis": 轴,
                    "metrics": {k: v for k, v in m.items()},
                }
            )
            print(
                f"  {名称:<18} ATE {m['ATE_RMSE']:7.3f} | 高程 {m['高程_RMSE']:6.3f} | "
                f"RPE {m['RPE_平移_RMSE']:6.3f} | 漂移 {m['单位距离漂移_m_per_m'] * 100:5.2f}%"
            )

    总耗时 = time.perf_counter() - 总开始
    模型哈希 = hashlib.sha256(模型路径.read_bytes()).hexdigest()
    (运行目录 / "消融指标.json").write_text(
        json.dumps(
            {
                "实验编号": 实验编号,
                "Git版本": _git_sha(),
                "仿真批次": 批次[-1].name,
                "模型文件": 模型路径.name,
                "模型SHA256": 模型哈希,
                "数据类型": "物理仿真（非 KITTI）",
                "前端": "模拟里程计（真值相对位姿+噪声；非 LIO-SAM、非 ICP）",
                "结果": 结果,
                "总耗时_s": 总耗时,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (运行目录 / "实验参数.json").write_text(
        json.dumps(
            {
                "实验编号": 实验编号,
                "Git版本": _git_sha(),
                "仿真批次": 批次[-1].name,
                "模型路径": str(模型路径.relative_to(项目根)),
                "模型SHA256": 模型哈希,
                "序列": 序列列表,
                "消融条目": [row[0] for row in 消融表],
                "里程计噪声": 里程计噪声,
                "里程计注入": 里程计注入,
                "姿态先验": 姿态先验,
                "求解器": 求解器,
                "随机种子": 随机种子,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("-" * 92)
    print(f"总耗时 {总耗时:.1f} s，结果目录 {运行目录}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
