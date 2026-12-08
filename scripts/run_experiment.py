#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 7：端到端联合优化实验（对比 / 消融）。

用法：
    python scripts/run_experiment.py --sequences SIM-rough-20261208
    python scripts/run_experiment.py            # 默认跑测试集两条序列

诚实边界（写进产物与终端）：
    1. 前端为 **Python 点到点 ICP**（工程替代），不是 LIO-SAM 的 scan-to-map 前端；
    2. 数据为**物理仿真**，非 KITTI 真实数据；
    3. 无回环（单序列内无闭合），回环对比 LOOP-001 待 ROS 2 环境；
    4. 分数不可与论文 KITTI 数值直接比较。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

项目根 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(项目根 / "python"))

from nhc_lio.data.adapters import SimulationAdapter  # noqa: E402
from nhc_lio.evaluation import metrics  # noqa: E402
from nhc_lio.factors.adaptive_noise import NhcNoiseConfig  # noqa: E402
from nhc_lio.geometry.se3 import rot_to_rpy  # noqa: E402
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
    # ===================== 实验配置（唯一参数源） =====================
    实验编号 = "NHC-LIO-003"
    数据集目录 = 项目根 / "data" / "processed" / "sim_v1_w10"
    仿真批次 = 项目根 / "data" / "raw" / "simulation"
    模型路径 = 项目根 / "checkpoints" / "nhc_net_full.onnx"
    序列列表 = ["SIM-rough-20261208", "SIM-low_friction-20261208"]
    方案列表 = ["base", "nhc_i", "nhc_ii", "nhc_iii", "oracle"]
    关键帧步长 = 1
    输入窗口 = 10
    ICP配置 = IcpConfig(
        voxel_size=0.8,
        max_iterations=25,
        max_correspondence=1.0,
        min_inliers=200,
        convergence=1e-4,
    )
    里程计噪声 = {
        "sigma_trans": 0.08,
        "sigma_rot": 0.02,
        "sigma_scale": 2.0,
    }
    先验噪声 = (1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6)
    NHC噪声 = NhcNoiseConfig(
        sigma_min=0.05,
        sigma_max=1.0,
        scale_y=1.0,
        fixed_sigma_lat=0.05,
        fixed_sigma_up=0.05,
    )
    求解器 = {"max_iterations": 12, "damping": 1e-6, "tolerance": 1e-8, "fd_epsilon": 1e-6}
    运行根目录 = 项目根 / "runs"
    对齐方式 = "固定首帧对齐（非 Umeyama）"
    里程计来源 = "truth_noise"          # 或 "icp"；当前仿真场景 ICP 可观测性弱（见失败案例）
    里程计注入噪声 = {"平移_m": 0.06, "旋转_rad": 0.002}
    姿态先验 = {"启用": True, "来源": "gyro", "标准差_rad": 0.02}  # 已修正为图初始化帧（见实验文档 §九）
    随机种子 = 20261208
    # =================================================================

    parser = argparse.ArgumentParser(description="NHC-LIO 端到端实验（阶段 7）")
    parser.add_argument("--sequences", nargs="*", default=序列列表, help="仿真序列 ID 列表")
    parser.add_argument("--variants", nargs="*", default=方案列表, help="方案列表")
    parser.add_argument("--out", type=Path, default=None, help="输出目录（默认 runs/<实验编号>_<时间戳>）")
    args = parser.parse_args()
    # 允许逗号分隔写法：--sequences A,B
    args.sequences = [x for item in args.sequences for x in item.split(",") if x]
    args.variants = [x for item in args.variants for x in item.split(",") if x]

    np.random.seed(随机种子)
    时间戳 = datetime.now().strftime("%Y%m%d_%H%M%S")
    运行目录 = args.out or (运行根目录 / f"{实验编号}_{时间戳}")
    运行目录.mkdir(parents=True, exist_ok=True)
    (运行目录 / "轨迹").mkdir(exist_ok=True)

    批次 = sorted([p for p in 仿真批次.glob("sim_*") if p.is_dir()])
    if not 批次:
        print(f"错误：{仿真批次} 下没有采集批次，请先运行 scripts/run_simulation.py", file=sys.stderr)
        return 2
    adapter = SimulationAdapter(root=批次[-1], git_sha=_git_sha(), data_version="sim-v1")

    stats = json.loads((数据集目录 / "stats.json").read_text(encoding="utf-8"))
    predictor = NhcOnnxPredictor(
        OnnxPredictorConfig(
            model_path=模型路径,
            input_name="imu_window",
            output_name="v_lat_vup",
            window_size=输入窗口,
            channels=9,
            feature_mean=tuple(stats["mean"]),
            feature_std=tuple(stats["std"]),
        )
    )

    config = PipelineConfig(
        icp=ICP配置,
        frame_stride=关键帧步长,
        imu_window=输入窗口,
        odom_sigma_trans=里程计噪声["sigma_trans"],
        odom_sigma_rot=里程计噪声["sigma_rot"],
        odom_sigma_scale=里程计噪声["sigma_scale"],
        prior_sigma=先验噪声,
        noise=NHC噪声,
        max_iterations=求解器["max_iterations"],
        damping=求解器["damping"],
        tolerance=求解器["tolerance"],
        fd_epsilon=求解器["fd_epsilon"],
        nc_initial_guess=True,
        odometry_source=里程计来源,
        odom_noise_trans=里程计注入噪声["平移_m"],
        odom_noise_rot=里程计注入噪声["旋转_rad"],
        random_seed=随机种子,
        attitude_sigma=姿态先验["标准差_rad"],
        use_attitude_prior=姿态先验["启用"],
        attitude_source=姿态先验["来源"],
        nhc_axes="both",
    )

    print("=" * 84)
    print("NHC-LIO 端到端联合优化实验（阶段 7）")
    print("=" * 84)
    print(f"实验编号   : {实验编号}")
    print(f"仿真批次   : {批次[-1].name}")
    print(f"序列       : {'，'.join(args.sequences)}")
    print(f"方案       : {'，'.join(args.variants)}")
    print(f"里程计来源 : {里程计来源}（truth_noise=真值相对位姿注入噪声以模拟 LiDAR 里程计；非 LIO-SAM 实测）")
    print(f"数据       : 物理仿真（非 KITTI）")
    print(f"模型       : {模型路径.name}（{模型路径.stat().st_size / 1024:.0f} KB）")
    print(f"输出目录   : {运行目录}")
    print("-" * 84)

    全部结果: list[dict] = []
    总开始 = time.perf_counter()

    for 序列ID in args.sequences:
        print(f"■ 序列 {序列ID}")
        sequence = adapter.load_sequence(序列ID)
        keyframes = build_keyframes(sequence, config)
        truth = truth_trajectory(sequence, keyframes)
        print(f"  关键帧 {len(keyframes)} 个，时长 {keyframes[-1].time - keyframes[0].time:.1f} s")

        t0 = time.perf_counter()
        prepared = prepare_odometry(keyframes, config, sequence, truth)
        里程计耗时 = time.perf_counter() - t0
        if 里程计来源 == "icp":
            内点率 = np.array([d["ICP内点率"] for d in prepared[2]], dtype=float)
            内点率均值: float | None = float(内点率.mean())
            print(
                f"  ICP 里程计：耗时 {里程计耗时:.1f} s，内点率均值 {内点率均值:.3f}，"
                f"最小 {float(内点率.min()):.3f}"
            )
        else:
            内点率均值 = None
            print(
                f"  模拟里程计（truth_noise）：耗时 {里程计耗时:.2f} s，"
                f"注噪 平移={里程计注入噪声['平移_m']} m / 旋转={里程计注入噪声['旋转_rad']} rad（非 ICP）"
            )

        for 方案 in args.variants:
            t1 = time.perf_counter()
            结果 = run_variant(sequence, keyframes, 方案, config, predictor, truth, prepared=prepared)
            耗时 = time.perf_counter() - t1
            m = 结果["metrics"]
            print(
                f"  [{方案:<8}] ATE_RMSE {m['ATE_RMSE']:7.3f} m | 高程_RMSE {m['高程_RMSE']:7.3f} m | "
                f"RPE平移 {m['RPE_平移_RMSE']:6.3f} m | 漂移 {m['单位距离漂移_m_per_m'] * 100:5.2f}% | "
                f"NHC因子 {m['NHC因子数']:>3} | {耗时:.1f} s"
            )
            对齐位姿 = metrics.fixed_first_alignment(结果["poses"], truth)
            轨迹文件 = 运行目录 / "轨迹" / f"{序列ID}_{方案}.csv"
            with 轨迹文件.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["时间_s", "x_m", "y_m", "z_m", "roll_rad", "pitch_rad", "yaw_rad", "平移误差_m"])
                for t, pose, err_i in zip(结果["times"], 对齐位姿, 结果["平移误差序列"]):
                    r, p, y = rot_to_rpy(pose[:3, :3])
                    writer.writerow(
                        [
                            f"{t:.6f}",
                            f"{pose[0, 3]:.6f}",
                            f"{pose[1, 3]:.6f}",
                            f"{pose[2, 3]:.6f}",
                            f"{r:.6f}",
                            f"{p:.6f}",
                            f"{y:.6f}",
                            f"{float(err_i):.6f}",
                        ]
                    )
            全部结果.append(
                {
                    "sequence": 序列ID,
                    "variant": 方案,
                    "metrics": {k: v for k, v in m.items()},
                    "耗时_s": 耗时,
                    "轨迹文件": str(轨迹文件.relative_to(运行目录)),
                    "ICP内点率均值": 内点率均值,
                }
            )

    总耗时 = time.perf_counter() - 总开始
    前端说明 = (
        "Python 点到点 ICP（替代 LIO-SAM 前端）"
        if 里程计来源 == "icp"
        else "模拟里程计（真值相对位姿 + 注入噪声；非 LIO-SAM、非 ICP）"
    )
    模型哈希 = hashlib.sha256(模型路径.read_bytes()).hexdigest()
    (运行目录 / "评价指标.json").write_text(
        json.dumps(
            {
                "实验编号": 实验编号,
                "Git版本": _git_sha(),
                "仿真批次": 批次[-1].name,
                "模型文件": 模型路径.name,
                "模型SHA256": 模型哈希,
                "数据类型": "物理仿真（非 KITTI）",
                "前端": 前端说明,
                "里程计来源": 里程计来源,
                "对齐方式": 对齐方式,
                "回环": "关闭（单序列无闭合）",
                "结果": 全部结果,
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
                "数据集目录": str(数据集目录.relative_to(项目根)),
                "模型路径": str(模型路径.relative_to(项目根)),
                "模型SHA256": 模型哈希,
                "序列": args.sequences,
                "方案": args.variants,
                "关键帧步长": 关键帧步长,
                "输入窗口": 输入窗口,
                "里程计来源": 里程计来源,
                "里程计注入噪声": 里程计注入噪声,
                "ICP": {
                    "体素_m": ICP配置.voxel_size,
                    "最大迭代": ICP配置.max_iterations,
                    "对应距离_m": ICP配置.max_correspondence,
                    "最少内点": ICP配置.min_inliers,
                    "收敛阈值_m": ICP配置.convergence,
                },
                "里程计噪声": 里程计噪声,
                "姿态先验": 姿态先验,
                "NHC噪声": {
                    "sigma_min": NHC噪声.sigma_min,
                    "sigma_max": NHC噪声.sigma_max,
                    "S_Y": NHC噪声.scale_y,
                    "fixed_sigma_lat": NHC噪声.fixed_sigma_lat,
                    "fixed_sigma_up": NHC噪声.fixed_sigma_up,
                },
                "求解器": 求解器,
                "随机种子": 随机种子,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("-" * 84)
    print(f"{'序列':<26}{'方案':<9}{'ATE_RMSE':>9}{'高程_RMSE':>10}{'RPE平移':>9}{'漂移%':>7}")
    for row in 全部结果:
        m = row["metrics"]
        print(
            f"{row['sequence']:<26}{row['variant']:<9}{m['ATE_RMSE']:>9.3f}{m['高程_RMSE']:>10.3f}"
            f"{m['RPE_平移_RMSE']:>9.3f}{m['单位距离漂移_m_per_m'] * 100:>7.2f}"
        )
    print("-" * 84)
    print(f"总耗时     : {总耗时:.1f} s")
    print(f"结果目录   : {运行目录}")
    print("声明：以上为『Python ICP 前端 + 物理仿真数据』结果，非 LIO-SAM 原版、非 KITTI 真实数据。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
