#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""C++ ↔ Python 数值对齐工具（阶段 5 验收项，需在装好 ROS 2/ONNX Runtime 的机器上执行）。

流程：
    ① python scripts/check_onnx_alignment.py --prepare
       - 从测试集取 N 个样本，按训练集统计量归一化
       - 写出 tests/cpp/alignment_inputs.txt（每行 90 个数，已归一化）
       - 写出 tests/cpp/alignment_python_outputs.txt（每行 2 个数，Python ORT 参考输出）
    ② C++ 侧运行 tests/cpp/onnx_alignment.cpp 生成 cpp_out.txt
    ③ python scripts/check_onnx_alignment.py --compare cpp_out.txt

约定：
    - `alignment_inputs.txt` 中的数值**已归一化**，C++ 侧不再做归一化（避免二次变换误差）；
    - 比对阈值在 main() 中显式设置（默认 1e-6）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

项目根 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(项目根 / "python"))


def 生成样本(数据集目录: Path, 模型路径: Path, 样本数: int, 输出目录: Path) -> int:
    """从测试集抽取样本并生成 Python 参考输出。"""
    import onnxruntime as ort

    测试 = np.load(数据集目录 / "test.npz")
    统计 = json.loads((数据集目录 / "stats.json").read_text(encoding="utf-8"))
    均值 = np.asarray(统计["mean"], dtype=np.float32)
    标准差 = np.asarray(统计["std"], dtype=np.float32)

    总数 = 测试["x"].shape[0]
    索引 = np.linspace(0, 总数 - 1, min(样本数, 总数), dtype=int)
    x = ((测试["x"][索引].astype(np.float32) - 均值) / 标准差).astype(np.float32)
    会话 = ort.InferenceSession(str(模型路径), providers=["CPUExecutionProvider"])
    输出 = 会话.run(["v_lat_vup"], {"imu_window": x[:, None, :, :]})[0]

    输出目录.mkdir(parents=True, exist_ok=True)
    输入文件 = 输出目录 / "alignment_inputs.txt"
    参考文件 = 输出目录 / "alignment_python_outputs.txt"
    with 输入文件.open("w", encoding="utf-8", newline="\n") as fh:
        for 窗口 in x.reshape(x.shape[0], -1):
            fh.write(" ".join(f"{v:.9f}" for v in 窗口) + "\n")
    with 参考文件.open("w", encoding="utf-8", newline="\n") as fh:
        for 行 in 输出:
            fh.write(" ".join(f"{v:.9f}" for v in 行) + "\n")

    print(f"样本数        : {x.shape[0]}（每行 {x.shape[1] * x.shape[2]} 个数）")
    print(f"输入文件      : {输入文件}")
    print(f"参考输出      : {参考文件}")
    print(f"模型          : {模型路径}（{模型路径.stat().st_size / 1024:.0f} KB）")
    return 0


def 比对(参考文件: Path, cpp文件: Path, 阈值: float) -> int:
    """比对 C++ 与 Python 输出。"""
    if not cpp文件.is_file():
        print(f"错误：未找到 C++ 输出文件 {cpp文件}", file=sys.stderr)
        return 2
    参考 = np.loadtxt(参考文件, dtype=float)
    cpp = np.loadtxt(cpp文件, dtype=float)
    if 参考.shape != cpp.shape:
        print(f"错误：形状不一致 参考{参考.shape} vs C++{cpp.shape}", file=sys.stderr)
        return 2
    误差 = np.abs(参考 - cpp)
    最大 = float(误差.max())
    print(f"样本数        : {参考.shape[0]}")
    print(f"最大绝对误差  : {最大:.3e}")
    print(f"平均绝对误差  : {float(误差.mean()):.3e}")
    if 最大 <= 阈值:
        print(f"数值对齐通过：最大绝对误差 = {最大:.3e}（阈值 {阈值:.1e}）")
        return 0
    print(f"数值对齐失败：最大绝对误差 = {最大:.3e} 超过阈值 {阈值:.1e}", file=sys.stderr)
    return 1


def main() -> int:
    # ===================== 对齐配置（唯一参数源） =====================
    数据集目录 = 项目根 / "data" / "processed" / "sim_v1_w10"
    模型路径 = 项目根 / "checkpoints" / "nhc_net_full.onnx"
    输出目录 = 项目根 / "tests" / "cpp"
    样本数 = 64
    比对阈值 = 1e-6
    # =================================================================

    parser = argparse.ArgumentParser(description="C++ ↔ Python ONNX 数值对齐")
    模式 = parser.add_mutually_exclusive_group()
    模式.add_argument("--prepare", action="store_true", help="生成对齐输入与 Python 参考输出（默认）")
    模式.add_argument("--compare", type=Path, metavar="CPP_OUT", help="比对 C++ 输出文件")
    args = parser.parse_args()

    if args.compare is not None:
        return 比对(输出目录 / "alignment_python_outputs.txt", args.compare, 比对阈值)

    if not 模型路径.is_file():
        print(f"错误：模型不存在 {模型路径}（先运行训练脚本 --mode full）", file=sys.stderr)
        return 2
    return 生成样本(数据集目录, 模型路径, 样本数, 输出目录)


if __name__ == "__main__":
    raise SystemExit(main())
