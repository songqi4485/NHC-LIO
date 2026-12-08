#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NHC-Net 训练入口（阶段 5）。

用法：
    python python/nhc_lio/training/train_nhc_net.py --mode quick
    python python/nhc_lio/training/train_nhc_net.py --mode full

纪律：
    1. 所有训练参数在 ``main()`` 中显式设置（网络结构、批大小、学习率、调度、种子、输出路径）；
    2. 归一化统计量只从训练集计算（``stats.json``），验证/测试不参与拟合；
    3. 终端输出全中文；原始诊断（如 torch 警告）保留在日志文件中；
    4. 训练产物写入 ``runs/<实验编号>/``，权重写入 ``checkpoints/``（均不入库）。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

项目根 = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(项目根 / "python"))

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from dataclasses import asdict  # noqa: E402

from nhc_lio.models.nhc_net import NHCNet, NHCNetConfig, count_parameters  # noqa: E402
from nhc_lio.models.onnx_export import (  # noqa: E402
    export_onnx,
    file_sha256,
    measure_latency,
    verify_consistency,
)


def _配置字典(配置: NHCNetConfig) -> dict:
    """把网络配置转为仅含基础类型的字典（torch 2.6 的 weights_only 允许）。"""
    return json.loads(json.dumps(asdict(配置)))


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(项目根), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        )
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def _统计(pred: np.ndarray, target: np.ndarray) -> dict:
    """单通道 RMSE/MAE/相关系数。"""
    err = pred - target
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    if pred.std() < 1e-12 or target.std() < 1e-12:
        corr = float("nan")
    else:
        corr = float(np.corrcoef(pred, target)[0, 1])
    return {"RMSE": rmse, "MAE": mae, "相关系数": corr, "最大绝对误差": float(np.max(np.abs(err)))}


def main() -> int:
    # ===================== 训练配置（唯一参数源） =====================
    模式 = "full"                  # quick = 快速闭环；full = 完整训练
    数据集目录 = 项目根 / "data" / "processed" / "sim_v1_w10"
    运行根目录 = 项目根 / "runs"
    检查点目录 = 项目根 / "checkpoints"
    实验编号 = "NHC-001"
    批大小 = 128
    学习率 = 5e-3                  # 论文：初始 0.005
    权重衰减 = 0.0
    调度轮次 = (500, 1200)         # 学习率 ×0.5 的 epoch 里程碑（工程选择 U3）
    调度衰减 = 0.5
    快速轮次 = 3
    完整轮次 = 1500                # 论文 15000，本机算力下的缩短版（差异登记 T-18）
    随机种子 = 20261208
    使用归一化 = True
    推理预热次数 = 10
    推理重复次数 = 200
    opset = 17
    输入名 = "imu_window"
    输出名 = "v_lat_vup"
    网络配置 = NHCNetConfig(
        window_size=10,
        channels=9,
        conv_channels=(32, 64, 128),
        conv_kernels=(1, 3, 2),
        conv_paddings=(0, 1, 0),
        fc_dims=(100, 50),
        output_dim=2,
        dropout=0.2,
    )
    # =============================================================

    parser = argparse.ArgumentParser(description="NHC-Net 训练（阶段 5）")
    parser.add_argument("--mode", choices=("quick", "full"), default=模式)
    parser.add_argument("--epochs", type=int, default=None, help="覆盖训练轮数")
    parser.add_argument("--dataset", type=Path, default=数据集目录)
    args = parser.parse_args()

    轮次 = 快速轮次 if args.mode == "quick" else 完整轮次
    if args.epochs is not None:
        轮次 = args.epochs

    torch.manual_seed(随机种子)
    np.random.seed(随机种子)
    设备 = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    时间戳 = datetime.now().strftime("%Y%m%d_%H%M%S")
    运行目录 = 运行根目录 / f"{实验编号}_{args.mode}_{时间戳}"
    运行目录.mkdir(parents=True, exist_ok=True)
    检查点目录.mkdir(parents=True, exist_ok=True)
    权重路径 = 检查点目录 / f"nhc_net_{args.mode}.pt"
    onnx路径 = 检查点目录 / f"nhc_net_{args.mode}.onnx"

    print("=" * 78)
    print("NHC-Net 训练（论文 Fig.2 结构）")
    print("=" * 78)
    print(f"模式           : {args.mode}（{'快速闭环，不作为最终性能结论' if args.mode == 'quick' else '完整仿真训练'}）")
    print(f"数据集         : {args.dataset}")
    print(f"设备           : {设备}（{torch.cuda.get_device_name(0) if 设备.type == 'cuda' else 'CPU'}）")
    print(f"网络           : 通道 {网络配置.conv_channels}，核 {网络配置.conv_kernels}，"
          f"FC {网络配置.fc_dims}，Dropout {网络配置.dropout}")
    print(f"批大小/轮次    : {批大小} / {轮次}")
    print(f"学习率         : {学习率}（里程碑 {调度轮次} ×{调度衰减}）")
    print(f"归一化         : {使用归一化}（统计量仅来自训练集）")
    print(f"随机种子       : {随机种子}")
    print(f"运行目录       : {运行目录}")

    训练 = np.load(args.dataset / "train.npz")
    验证 = np.load(args.dataset / "val.npz")
    测试 = np.load(args.dataset / "test.npz")
    stats = json.loads((args.dataset / "stats.json").read_text(encoding="utf-8"))
    均值 = np.asarray(stats["mean"], dtype=np.float32)
    标准差 = np.asarray(stats["std"], dtype=np.float32)

    def _准备(split: dict) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
        x = split["x"].astype(np.float32)
        if 使用归一化:
            x = (x - 均值) / 标准差
        return (
            torch.from_numpy(x[:, None, :, :]),
            torch.from_numpy(split["y"].astype(np.float32)),
            split["terrain"],
        )

    x训练, y训练, _ = _准备(训练)
    x验证, y验证, _ = _准备(验证)
    x测试, y测试, 测试地形 = _准备(测试)
    print(f"样本量         : 训练 {x训练.shape[0]}，验证 {x验证.shape[0]}，测试 {x测试.shape[0]}")

    模型 = NHCNet(网络配置).to(设备)
    print(f"参数量         : {count_parameters(模型):,}")
    优化器 = torch.optim.Adam(模型.parameters(), lr=学习率, weight_decay=权重衰减)
    调度器 = torch.optim.lr_scheduler.MultiStepLR(优化器, milestones=list(调度轮次), gamma=调度衰减)
    损失函数 = nn.MSELoss()

    训练集 = TensorDataset(x训练, y训练)
    训练加载器 = DataLoader(训练集, batch_size=批大小, shuffle=True, drop_last=False)
    验证加载器 = DataLoader(TensorDataset(x验证, y验证), batch_size=批大小, shuffle=False)

    历史: list[dict] = []
    最佳验证 = math.inf
    开始 = time.perf_counter()

    for epoch in range(1, 轮次 + 1):
        模型.train()
        累计 = 0.0
        for xb, yb in 训练加载器:
            xb, yb = xb.to(设备), yb.to(设备)
            优化器.zero_grad(set_to_none=True)
            预测 = 模型(xb)
            损失 = 损失函数(预测, yb)
            损失.backward()
            优化器.step()
            累计 += float(损失.item()) * xb.shape[0]
        训练损失 = 累计 / len(训练集)

        模型.eval()
        验证累计 = 0.0
        with torch.no_grad():
            for xb, yb in 验证加载器:
                xb, yb = xb.to(设备), yb.to(设备)
                验证累计 += float(损失函数(模型(xb), yb).item()) * xb.shape[0]
        验证损失 = 验证累计 / len(x验证)

        当前学习率 = 优化器.param_groups[0]["lr"]
        历史.append(
            {"轮次": epoch, "训练损失": 训练损失, "验证损失": 验证损失, "学习率": 当前学习率}
        )
        调度器.step()

        if 验证损失 < 最佳验证:
            最佳验证 = 验证损失
            torch.save({"model": 模型.state_dict(), "config": _配置字典(网络配置), "stats": stats}, 权重路径)

        if epoch == 1 or epoch % max(1, 轮次 // 10) == 0 or epoch == 轮次:
            print(
                f"  轮次 {epoch:>5}/{轮次}  训练损失 {训练损失:.6f}  验证损失 {验证损失:.6f}  "
                f"学习率 {当前学习率:.5f}"
            )

    训练耗时 = time.perf_counter() - 开始
    torch.save({"model": 模型.state_dict(), "config": _配置字典(网络配置), "stats": stats}, 检查点目录 / f"nhc_net_{args.mode}_last.pt")
    模型.load_state_dict(torch.load(权重路径, map_location=设备)["model"])
    模型.eval()

    # ---- 测试集评估 ----
    with torch.no_grad():
        预测_test = 模型(x测试.to(设备)).cpu().numpy()
    真值 = 测试["y"]
    lat = _统计(预测_test[:, 0], 真值[:, 0])
    up = _统计(预测_test[:, 1], 真值[:, 1])

    分地形: dict[str, dict] = {}
    for 地形 in sorted(set(测试地形.tolist())):
        掩码 = 测试地形 == 地形
        分地形[地形] = {
            "样本数": int(掩码.sum()),
            "v_lat_RMSE": float(np.sqrt(np.mean((预测_test[掩码, 0] - 真值[掩码, 0]) ** 2))),
            "v_up_RMSE": float(np.sqrt(np.mean((预测_test[掩码, 1] - 真值[掩码, 1]) ** 2))),
        }

    # ---- ONNX 导出与一致性（ONNX/ORT 走 CPU，导出用 CPU 权重副本）----
    导出模型 = NHCNet(网络配置)
    导出模型.load_state_dict({k: v.cpu() for k, v in 模型.state_dict().items()})
    导出模型.eval()
    onnx路径 = export_onnx(导出模型, 10, 9, onnx路径, opset, 输入名, 输出名, dynamic_batch=True)
    最大误差 = verify_consistency(导出模型, onnx路径, x测试[:64].numpy(), 输入名, 输出名)
    延迟中位, 延迟p95 = measure_latency(onnx路径, x测试[:1].numpy(), 输入名, 输出名, 推理预热次数, 推理重复次数)

    # ---- 落盘 ----
    with (运行目录 / "训练历史.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["轮次", "训练损失", "验证损失", "学习率"])
        writer.writeheader()
        writer.writerows(历史)

    指标 = {
        "实验编号": 实验编号,
        "模式": args.mode,
        "Git版本": _git_sha(),
        "数据集": str(args.dataset),
        "训练轮次": 轮次,
        "批大小": 批大小,
        "初始学习率": 学习率,
        "随机种子": 随机种子,
        "设备": str(设备),
        "参数量": count_parameters(模型),
        "训练耗时_s": 训练耗时,
        "最佳验证损失": 最佳验证,
        "测试集_v_lat": lat,
        "测试集_v_up": up,
        "分地形": 分地形,
        "ONNX": {
            "路径": str(onnx路径),
            "SHA256": file_sha256(onnx路径),
            "文件大小_字节": onnx路径.stat().st_size,
            "opset": opset,
            "PyTorch与ORT最大绝对误差": 最大误差,
            "推理延迟中位_ms": 延迟中位,
            "推理延迟P95_ms": 延迟p95,
            "输入": f"{输入名}: (1,1,10,9)",
            "输出": f"{输出名}: (1,2)",
        },
        "归一化": {"启用": 使用归一化, "均值": stats["mean"], "标准差": stats["std"]},
    }
    (运行目录 / "评价指标.json").write_text(json.dumps(指标, ensure_ascii=False, indent=2), encoding="utf-8")
    (运行目录 / "实验参数.json").write_text(
        json.dumps(
            {
                "模式": args.mode,
                "网络配置": {
                    "window_size": 网络配置.window_size,
                    "channels": 网络配置.channels,
                    "conv_channels": list(网络配置.conv_channels),
                    "conv_kernels": list(网络配置.conv_kernels),
                    "conv_paddings": list(网络配置.conv_paddings),
                    "fc_dims": list(网络配置.fc_dims),
                    "output_dim": 网络配置.output_dim,
                    "dropout": 网络配置.dropout,
                },
                "批大小": 批大小,
                "学习率": 学习率,
                "调度轮次": list(调度轮次),
                "调度衰减": 调度衰减,
                "轮次": 轮次,
                "随机种子": 随机种子,
                "使用归一化": 使用归一化,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("-" * 78)
    print(f"训练耗时       : {训练耗时:.1f} s")
    print(f"最佳验证损失   : {最佳验证:.6f}")
    print(f"测试集 v_lat   : RMSE {lat['RMSE']:.4f} m/s，MAE {lat['MAE']:.4f} m/s，相关系数 {lat['相关系数']:.3f}")
    print(f"测试集 v_up    : RMSE {up['RMSE']:.4f} m/s，MAE {up['MAE']:.4f} m/s，相关系数 {up['相关系数']:.3f}")
    for 地形, m in 分地形.items():
        print(f"  地形 {地形:<14} 样本 {m['样本数']:>5}  v_lat RMSE {m['v_lat_RMSE']:.4f}  v_up RMSE {m['v_up_RMSE']:.4f}")
    print(f"ONNX           : {onnx路径}（{onnx路径.stat().st_size / 1024:.1f} KB）")
    print(f"数值一致性     : PyTorch 与 ONNX Runtime 最大绝对误差 {最大误差:.3e}")
    print(f"推理延迟       : 中位 {延迟中位:.3f} ms，P95 {延迟p95:.3f} ms（CPU，单样本）")
    print(f"指标文件       : {运行目录 / '评价指标.json'}")
    print("说明：快速档仅用于验证链路，不得作为论文性能结论。" if args.mode == "quick" else "说明：完整档为仿真数据训练结果，不得与论文 KITTI 数值直接比较。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
