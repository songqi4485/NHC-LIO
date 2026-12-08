# -*- coding: utf-8 -*-
"""论文 Fig.1~Fig.11 的中文图表生成（阶段 8）。

原则：
    1. **结构图**（Fig.1~Fig.3）按实际代码结构重绘，不照搬论文版式；
    2. **实验图**（Fig.4~Fig.10）必须读取真实运行产物（训练历史、评估轨迹、模型预测），
       不允许使用示意数据；Fig.11（回环）因无闭合路线**未测试**，图中显式标注；
    3. 每张图都带数据来源、实验编号、Git SHA 与单位；
    4. 同时输出 PNG（150 dpi）与 PDF（矢量）。
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .style import configure_chinese_style


@dataclass(frozen=True)
class 图注信息:
    """图注元信息（数据来源、实验编号、Git SHA）。"""

    数据来源: str
    实验编号: str
    git_sha: str


def _footer(fig, info: 图注信息) -> None:
    """在画布底部写数据来源与版本信息。"""
    fig.text(
        0.01,
        0.005,
        f"数据来源：{info.数据来源}｜实验编号：{info.实验编号}｜Git：{info.git_sha[:12]}",
        fontsize=7,
        color="#555555",
    )


def _save(fig, out_dir: Path, name: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "pdf"):
        path = out_dir / f"{name}.{ext}"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        paths.append(path)
    return paths


def fig1_总体流程(out_dir: Path, info: 图注信息) -> list[Path]:
    """Fig.1 NHC-LIO 总体流程（按本工程实际模块绘制）。"""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    configure_chinese_style()
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    boxes = [
        (0.3, 3.5, 2.2, 1.0, "LiDAR 仿真/真实数据\n(ring + 逐点时间)"),
        (0.3, 1.9, 2.2, 1.0, "IMU 仿真/真实数据\n(200 Hz，含零偏)"),
        (3.0, 3.5, 2.2, 1.0, "轻量 LiDAR 前端\n(ICP / 替代 LIO-SAM)"),
        (3.0, 1.9, 2.2, 1.0, "NHC-Net 推理\n(10×9 → v_lat,v_up)"),
        (5.7, 2.7, 2.2, 1.2, "位姿图联合优化\n先验+里程计+NHC(+姿态)"),
        (8.3, 2.7, 2.2, 1.2, "轨迹/地图/指标\n(ATE、高程、RPE)"),
    ]
    for x, y, w, h, text in boxes:
        ax.add_patch(
            FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc="#eef4fb", ec="#3a6ea5", lw=1.4)
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.5)

    arrows = [
        ((2.5, 4.0), (3.0, 4.0)),
        ((2.5, 2.4), (3.0, 2.4)),
        ((4.1, 3.5), (5.7, 3.4)),
        ((4.1, 2.4), (5.7, 3.0)),
        ((7.9, 3.3), (8.3, 3.3)),
    ]
    for start, end in arrows:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="->", mutation_scale=14, color="#3a6ea5", lw=1.3))

    ax.text(6.8, 1.5, "NHC 因子：r_v = (1/τ)·[R_i^T(p_j−p_i)]_lat,up − v_net\n"
                      "自适应噪声：σ = clip(σ_min + v_od·|Δd_a|·S_Y, σ_min, σ_max)",
            ha="center", va="center", fontsize=9, bbox=dict(fc="#fff8e1", ec="#c9a227"))
    ax.set_title("图 1  NHC-LIO 总体流程与数据流（按本工程实际模块重绘）", fontsize=13)
    _footer(fig, info)
    return _save(fig, out_dir, "图01_总体流程")


def fig2_网络结构(out_dir: Path, info: 图注信息) -> list[Path]:
    """Fig.2 NHC-Net 结构（Conv 32/64/128 + FC 100/50/2）。"""
    import matplotlib.pyplot as plt

    configure_chinese_style()
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.axis("off")
    layers = [
        ("输入\n10×9", 0.4, "#e3f2fd"),
        ("Conv2d 1→32\n1×1 + BN + ReLU", 2.3, "#e8f5e9"),
        ("Conv2d 32→64\n3×3 + BN + ReLU", 4.4, "#e8f5e9"),
        ("Conv2d 64→128\n2×2 + BN + ReLU", 6.5, "#e8f5e9"),
        ("Flatten\n128×9×8=9216", 8.6, "#fff3e0"),
        ("FC 100\nDropout 0.2", 10.4, "#f3e5f5"),
        ("FC 50\nDropout 0.2", 12.0, "#f3e5f5"),
        ("输出 2\n[v_lat, v_up]", 13.6, "#ffebee"),
    ]
    for text, x, color in layers:
        ax.add_patch(plt.Rectangle((x, 1.0), 1.6, 1.4, fc=color, ec="#37474f", lw=1.2))
        ax.text(x + 0.8, 1.7, text, ha="center", va="center", fontsize=8.5)
    for i in range(len(layers) - 1):
        ax.annotate("", xy=(layers[i + 1][1] - 0.05, 1.7), xytext=(layers[i][1] + 1.65, 1.7),
                    arrowprops=dict(arrowstyle="->", color="#37474f"))
    ax.set_xlim(0, 15.4)
    ax.set_ylim(0.5, 3.2)
    ax.set_title("图 2  NHC-Net 网络结构（与 python/nhc_lio/models/nhc_net.py 一致）", fontsize=12)
    _footer(fig, info)
    return _save(fig, out_dir, "图02_网络结构")


def fig3_因子图(out_dir: Path, info: 图注信息) -> list[Path]:
    """Fig.3 因子图结构（与 pipeline/e2e.py 的边类型一致）。"""
    import matplotlib.pyplot as plt

    configure_chinese_style()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.axis("off")
    xs = np.linspace(0.8, 7.8, 5)
    for i, x in enumerate(xs):
        ax.plot(x, 1.6, "o", ms=16, color="#1e88e5")
        ax.text(x, 1.25, f"X{i}", ha="center", fontsize=10)
    for i in range(len(xs) - 1):
        ax.annotate("", xy=(xs[i + 1], 1.6), xytext=(xs[i], 1.6),
                    arrowprops=dict(arrowstyle="-", color="#616161", lw=2))
        ax.text((xs[i] + xs[i + 1]) / 2, 1.75, "里程计", ha="center", fontsize=8, color="#616161")
        ax.annotate("", xy=(xs[i + 1], 2.25), xytext=(xs[i], 2.25),
                    arrowprops=dict(arrowstyle="->", color="#d81b60", lw=1.6,
                                    connectionstyle="arc3,rad=-0.35"))
        ax.text((xs[i] + xs[i + 1]) / 2, 2.55, "NHC", ha="center", fontsize=8, color="#d81b60")
        ax.plot([xs[i], xs[i]], [1.6, 0.95], "^", ms=8, color="#43a047")
    ax.text(xs[0], 0.7, "先验", ha="center", fontsize=8, color="#43a047")
    for x in xs:
        ax.plot(x, 1.6, "^", ms=7, color="#8e24aa")
    ax.text(xs[-1] + 0.1, 1.55, "姿态观测(陀螺)", fontsize=8, color="#8e24aa")
    ax.set_xlim(0, 9)
    ax.set_ylim(0.4, 3.0)
    ax.set_title("图 3  NHC-LIO 因子图结构（先验 + 里程计 + NHC + 姿态观测）", fontsize=12)
    _footer(fig, info)
    return _save(fig, out_dir, "图03_因子图")


def fig4_训练损失(history_csv: Path, out_dir: Path, info: 图注信息) -> list[Path]:
    """Fig.4 训练/验证损失（真实训练历史）。"""
    import matplotlib.pyplot as plt

    configure_chinese_style()
    epochs, train, val = [], [], []
    with history_csv.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            epochs.append(int(row["轮次"]))
            train.append(float(row["训练损失"]))
            val.append(float(row["验证损失"]))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.semilogy(epochs, train, label="训练损失", lw=1.4)
    ax.semilogy(epochs, val, label="验证损失", lw=1.4)
    ax.set_xlabel("训练轮次（epoch）")
    ax.set_ylabel("MSE 损失（对数坐标）")
    ax.set_title("图 4  NHC-Net 训练/验证损失曲线")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    _footer(fig, info)
    return _save(fig, out_dir, "图04_训练损失")


def fig5_速度预测(预测: np.ndarray, 真值: np.ndarray, 时间: np.ndarray, 序列名: str,
                out_dir: Path, info: 图注信息) -> list[Path]:
    """Fig.5 横向/垂向速度预测与真值对比（真实模型推理）。"""
    import matplotlib.pyplot as plt

    configure_chinese_style()
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].plot(时间, 真值[:, 0], label="真值 v_lat", lw=1.2)
    axes[0].plot(时间, 预测[:, 0], label="预测 v_lat", lw=1.0, alpha=0.85)
    axes[0].set_ylabel("横向速度（m/s）")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.3)
    axes[1].plot(时间, 真值[:, 1], label="真值 v_up", lw=1.2)
    axes[1].plot(时间, 预测[:, 1], label="预测 v_up", lw=1.0, alpha=0.85)
    axes[1].set_ylabel("垂向速度（m/s）")
    axes[1].set_xlabel("时间（s）")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)
    fig.suptitle(f"图 5  速度预测与真值对比（序列 {序列名}）", fontsize=12)
    _footer(fig, info)
    return _save(fig, out_dir, "图05_速度预测对比")


def fig6_预测误差(预测: np.ndarray, 真值: np.ndarray, out_dir: Path, info: 图注信息) -> list[Path]:
    """Fig.6 预测误差（直方图 + 按时间误差）。"""
    import matplotlib.pyplot as plt

    configure_chinese_style()
    err = 预测 - 真值
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(err[:, 0], bins=60, alpha=0.75, label="v_lat 误差")
    axes[0].hist(err[:, 1], bins=60, alpha=0.55, label="v_up 误差")
    axes[0].set_xlabel("预测误差（m/s）")
    axes[0].set_ylabel("样本数")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[0].set_title("误差分布")
    axes[1].plot(np.abs(err[:, 0]), label="|v_lat 误差|", lw=0.8)
    axes[1].plot(np.abs(err[:, 1]), label="|v_up 误差|", lw=0.8, alpha=0.8)
    axes[1].set_xlabel("样本序号")
    axes[1].set_ylabel("绝对误差（m/s）")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    axes[1].set_title("误差随时间变化")
    fig.suptitle("图 6  横向/垂向速度预测误差", fontsize=12)
    _footer(fig, info)
    return _save(fig, out_dir, "图06_预测误差")


def fig7_轨迹对比(轨迹: dict[str, np.ndarray], 真值: np.ndarray, out_dir: Path, info: 图注信息,
                 序列名: str) -> list[Path]:
    """Fig.7 不同方案二维轨迹对比（真实运行轨迹）。"""
    import matplotlib.pyplot as plt

    configure_chinese_style()
    fig, ax = plt.subplots(figsize=(7.2, 6))
    ax.plot(真值[:, 0], 真值[:, 1], "k--", lw=1.6, label="真值")
    for 名称, traj in 轨迹.items():
        ax.plot(traj[:, 0], traj[:, 1], lw=1.2, label=名称)
    ax.set_xlabel("东向位移 x（m）")
    ax.set_ylabel("北向位移 y（m）")
    ax.set_title(f"图 7  不同方案二维轨迹对比（序列 {序列名}）")
    ax.axis("equal")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    _footer(fig, info)
    return _save(fig, out_dir, "图07_轨迹对比")


def fig8_误差箱线(误差表: dict[str, np.ndarray], out_dir: Path, info: 图注信息) -> list[Path]:
    """Fig.8 平移误差箱线图（真实每帧误差）。"""
    import matplotlib.pyplot as plt

    configure_chinese_style()
    names = list(误差表.keys())
    data = [误差表[n] for n in names]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.boxplot(data, tick_labels=names, showmeans=True)
    ax.set_ylabel("平移误差（m）")
    ax.set_title("图 8  定位平移误差箱线图")
    ax.grid(alpha=0.3, axis="y")
    plt.setp(ax.get_xticklabels(), rotation=15)
    _footer(fig, info)
    return _save(fig, out_dir, "图08_误差箱线图")


def fig9_点云地图(
    points_world: np.ndarray,
    out_dir: Path,
    info: 图注信息,
    拼接来源: str,
) -> list[Path]:
    """Fig.9 点云地图（全局俯视 + 局部放大）。"""
    import matplotlib.pyplot as plt

    configure_chinese_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ax = axes[0]
    ax.scatter(points_world[::5, 0], points_world[::5, 1], s=0.2, c=points_world[::5, 2], cmap="viridis")
    ax.set_xlabel("x（m）")
    ax.set_ylabel("y（m）")
    ax.set_title("全局俯视图")
    ax.axis("equal")

    centre = np.median(points_world[:, :2], axis=0)
    mask = (np.abs(points_world[:, 0] - centre[0]) < 25) & (np.abs(points_world[:, 1] - centre[1]) < 25)
    局部 = points_world[mask]
    ax = axes[1]
    ax.scatter(局部[:, 0], 局部[:, 1], s=1.0, c=局部[:, 2], cmap="viridis")
    ax.set_xlabel("x（m）")
    ax.set_ylabel("y（m）")
    ax.set_title("局部放大（±25 m）")
    ax.axis("equal")
    fig.suptitle(f"图 9  点云地图（{拼接来源}，颜色=高程 m）", fontsize=12)
    _footer(fig, info)
    return _save(fig, out_dir, "图09_点云地图")


def fig10_运动学关系(时间: np.ndarray, 前向: np.ndarray, 横向: np.ndarray, 航向: np.ndarray,
                   轨迹: np.ndarray, out_dir: Path, info: 图注信息, 序列名: str) -> list[Path]:
    """Fig.10 轨迹 + 前向/横向速度 + 横向速度与航向变化关系（真实真值数据）。"""
    import matplotlib.pyplot as plt

    configure_chinese_style()
    fig = plt.figure(figsize=(11, 6.6))
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.plot(轨迹[:, 0], 轨迹[:, 1], lw=1.2)
    ax1.set_title("轨迹（m）")
    ax1.set_xlabel("x（m）")
    ax1.set_ylabel("y（m）")
    ax1.axis("equal")

    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(时间, 前向, label="前向速度", lw=1.1)
    ax2.plot(时间, 横向, label="横向速度", lw=1.1, alpha=0.85)
    ax2.set_xlabel("时间（s）")
    ax2.set_ylabel("速度（m/s）")
    ax2.legend()
    ax2.grid(alpha=0.3)

    ax3 = fig.add_subplot(2, 2, 3)
    dpsi = np.diff(np.unwrap(航向))
    ax3.scatter(np.abs(dpsi) * 180 / np.pi, np.abs(横向[:-1]), s=6, alpha=0.6)
    ax3.set_xlabel("航向变化 |Δψ|（°/帧）")
    ax3.set_ylabel("|横向速度|（m/s）")
    ax3.set_title("横向速度与航向变化关系")
    ax3.grid(alpha=0.3)

    ax4 = fig.add_subplot(2, 2, 4)
    ax4.axis("off")
    ax4.text(0.02, 0.9, f"序列：{序列名}", fontsize=10)
    ax4.text(0.02, 0.75, f"前向速度均值：{前向.mean():.2f} m/s", fontsize=10)
    ax4.text(0.02, 0.6, f"横向速度 RMS：{np.sqrt(np.mean(横向 ** 2)):.3f} m/s", fontsize=10)
    ax4.text(0.02, 0.45, f"横向速度最大：{np.abs(横向).max():.3f} m/s", fontsize=10)
    ax4.text(0.02, 0.3, "说明：真值来自物理仿真（非 KITTI）", fontsize=9, color="#666666")
    fig.suptitle("图 10  轨迹、前向/横向速度与横向速度—航向变化关系", fontsize=12)
    _footer(fig, info)
    return _save(fig, out_dir, "图10_运动学关系")


def fig11_回环说明(out_dir: Path, info: 图注信息) -> list[Path]:
    """Fig.11 回环对比（未测试，显式占位并说明原因）。"""
    import matplotlib.pyplot as plt

    configure_chinese_style()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axis("off")
    ax.text(
        0.5, 0.68,
        "图 11  开启回环条件下的轨迹对比 —— 未测试",
        ha="center", fontsize=15, weight="bold", color="#b71c1c",
    )
    ax.text(
        0.5, 0.42,
        "原因：现有仿真路线均为开放路线（无闭合），且 LIO-SAM 回环链路需 ROS 2 环境（阻塞 B1）。\n"
        "计划：构造 8 字/环形闭合路线后，用回环边 + 位姿图优化做对比（LOOP-001）。",
        ha="center", fontsize=10.5, wrap=True,
    )
    ax.text(0.5, 0.18, "本图不使用任何示意数据冒充实验结果。", ha="center", fontsize=9, color="#666666")
    _footer(fig, info)
    return _save(fig, out_dir, "图11_回环对比_未测试")
