#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 8：生成论文 Fig.1~Fig.11 的中文图表。

用法：python scripts/make_figures.py
输出：results/figures/论文图复现/（PNG + PDF）
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

项目根 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(项目根 / "python"))

from nhc_lio.data.adapters import SimulationAdapter  # noqa: E402
from nhc_lio.pipeline.e2e import build_keyframes, truth_trajectory  # noqa: E402
from nhc_lio.pipeline.e2e import PipelineConfig  # noqa: E402
from nhc_lio.pipeline.lidar_odometry import IcpConfig  # noqa: E402
from nhc_lio.factors.adaptive_noise import NhcNoiseConfig  # noqa: E402
from nhc_lio.visualization import paper_figures as pf  # noqa: E402
from nhc_lio.visualization.style import configure_chinese_style  # noqa: E402


def _git_sha() -> str:
    try:
        out = subprocess.run(["git", "-C", str(项目根), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=False)
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def main() -> int:
    # ===================== 图表生成配置（唯一参数源） =====================
    数据来源 = "物理仿真（非 KITTI）"
    数据集目录 = 项目根 / "data" / "processed" / "sim_v1_w10"
    仿真批次目录 = 项目根 / "data" / "raw" / "simulation"
    训练运行目录 = 项目根 / "runs" / "NHC-001_full_20261208_220125"
    实验运行目录 = 项目根 / "runs" / "NHC-LIO-003_20261208_223011"
    输出目录 = 项目根 / "results" / "figures" / "论文图复现"
    序列名 = "SIM-low_friction-20261208"
    实验编号 = "NHC-LIO-003 / NHC-001"
    点云地图帧数 = 20
    图表序列 = ["base", "nhc_i", "nhc_ii", "nhc_iii", "oracle"]
    # ===================================================================

    git_sha = _git_sha()
    info = pf.图注信息(数据来源=数据来源, 实验编号=实验编号, git_sha=git_sha)
    configure_chinese_style()

    print("=" * 80)
    print("生成论文图 1~11（中文）")
    print("=" * 80)
    print(f"数据来源 : {数据来源}")
    print(f"输出目录 : {输出目录}")
    print("-" * 80)

    产物: list[Path] = []
    产物 += pf.fig1_总体流程(输出目录, info)
    产物 += pf.fig2_网络结构(输出目录, info)
    产物 += pf.fig3_因子图(输出目录, info)
    print("  图 1~3（结构图）完成")

    历史 = sorted(训练运行目录.glob("训练历史.csv"))
    if 历史:
        产物 += pf.fig4_训练损失(历史[-1], 输出目录, info)
        print(f"  图 4 完成（{历史[-1].name}）")

    # ---- 图 5/6：模型预测 vs 真值（测试集）----
    import torch

    from nhc_lio.models.nhc_net import NHCNet, NHCNetConfig

    测试 = np.load(数据集目录 / "test.npz")
    统计 = json.loads((数据集目录 / "stats.json").read_text(encoding="utf-8"))
    均值 = np.asarray(统计["mean"], dtype=np.float32)
    标准差 = np.asarray(统计["std"], dtype=np.float32)
    x = ((测试["x"].astype(np.float32) - 均值) / 标准差)[:, None, :, :]
    配置 = NHCNetConfig(window_size=10, channels=9, conv_channels=(32, 64, 128),
                        conv_kernels=(1, 3, 2), conv_paddings=(0, 1, 0), fc_dims=(100, 50),
                        output_dim=2, dropout=0.2)
    权重 = 项目根 / "checkpoints" / "nhc_net_full.pt"
    if 权重.is_file():
        模型 = NHCNet(配置)
        模型.load_state_dict(torch.load(权重, map_location="cpu")["model"])
        模型.eval()
        with torch.no_grad():
            预测 = 模型(torch.from_numpy(x)).numpy()
        真值 = 测试["y"]
        时间 = 测试["time"]
        产物 += pf.fig5_速度预测(预测, 真值, 时间, 序列名, 输出目录, info)
        产物 += pf.fig6_预测误差(预测, 真值, 输出目录, info)
        print("  图 5~6 完成（真实模型推理）")

    # ---- 图 7/8：轨迹与误差（真实运行）----
    轨迹目录 = 实验运行目录 / "轨迹"
    if 轨迹目录.is_dir():
        批次 = sorted([p for p in 仿真批次目录.glob("sim_*") if p.is_dir()])[-1]
        adapter = SimulationAdapter(root=批次, git_sha=git_sha, data_version="sim-v1")
        sequence = adapter.load_sequence(序列名)
        配置流水 = PipelineConfig(
            icp=IcpConfig(0.8, 25, 1.0, 200, 1e-4), frame_stride=1, imu_window=10,
            odom_sigma_trans=0.08, odom_sigma_rot=0.02, odom_sigma_scale=2.0,
            prior_sigma=(1e-6,) * 6, noise=NhcNoiseConfig(0.05, 1.0, 1.0, 0.05, 0.05),
            max_iterations=12, damping=1e-6, tolerance=1e-8, fd_epsilon=1e-6,
            nc_initial_guess=True, odometry_source="truth_noise", odom_noise_trans=0.06,
            odom_noise_rot=0.002, random_seed=20261208, attitude_sigma=0.02,
            use_attitude_prior=True, attitude_source="gyro", nhc_axes="both",
        )
        keyframes = build_keyframes(sequence, 配置流水)
        真值位姿 = truth_trajectory(sequence, keyframes)
        轨迹: dict[str, np.ndarray] = {}
        误差: dict[str, np.ndarray] = {}
        for 方案 in 图表序列:
            文件 = 轨迹目录 / f"{序列名}_{方案}.csv"
            if not 文件.is_file():
                continue
            行 = list(csv.DictReader(文件.open(encoding="utf-8")))
            位置 = np.array([[float(r["x_m"]), float(r["y_m"]), float(r["z_m"])] for r in 行])
            轨迹[方案] = 位置
            对齐 = 真值位姿[0] @ np.linalg.inv(
                np.block([[np.eye(3), np.zeros((3, 1))], [np.zeros((1, 3)), 1.0]])
            )
            误差[方案] = np.linalg.norm(位置 - 真值位姿[:, :3, 3], axis=1)
        if 轨迹:
            产物 += pf.fig7_轨迹对比(轨迹, 真值位姿[:, :3, 3], 输出目录, info, 序列名)
            产物 += pf.fig8_误差箱线(误差, 输出目录, info)
            print(f"  图 7~8 完成（{len(轨迹)} 条真实轨迹）")

        # ---- 图 9：点云地图（真值位姿拼接，抽样帧）----
        if sequence.lidar_frames:
            步长 = max(1, len(sequence.lidar_frames) // 点云地图帧数)
            拼接 = []
            for k in range(0, min(len(sequence.lidar_frames), len(真值位姿)), 步长):
                帧 = sequence.lidar_frames[k]["points"][:, :3]
                R = 真值位姿[k, :3, :3]
                p = 真值位姿[k, :3, 3]
                拼接.append(帧 @ R.T + p)
            拼接点 = np.vstack(拼接)
            产物 += pf.fig9_点云地图(拼接点, 输出目录, info)
            print(f"  图 9 完成（{len(拼接点)} 点，{len(拼接)} 帧）")

        # ---- 图 10：真值运动学 ----
        idx = np.array([kf.imu_index for kf in keyframes])
        产物 += pf.fig10_运动学关系(
            真值位姿[:, 0, 3] * 0 + sequence.imu_time[idx] - sequence.imu_time[0],
            sequence.velocity_body[idx, 0],
            sequence.velocity_body[idx, 1],
            sequence.rpy[idx, 2],
            真值位姿[:, :3, 3],
            输出目录, info, 序列名,
        )
        print("  图 10 完成（真值运动学）")

    产物 += pf.fig11_回环说明(输出目录, info)
    print("  图 11 完成（未测试占位，已说明原因）")

    print("-" * 80)
    print(f"共生成 {len(产物)} 个文件（PNG + PDF）于 {输出目录}")
    for p in sorted(产物):
        print(f"  {p.name}（{p.stat().st_size / 1024:.0f} KB）")
    print("声明：实验图全部来自真实运行产物；结构图为按代码重绘；图 11 未测试并已标注。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
