# -*- coding: utf-8 -*-
"""数据集构建：序列级划分 → 滑窗 → 归一化统计 → 落盘 + 质检。

输出（``data/processed/<数据集名>/``）：
    ``train.npz`` / ``val.npz`` / ``test.npz`` —— 各划分的 ``x``、``y``、``time``、``sequence``、``terrain``
    ``splits.json`` —— 序列 → 划分 的映射（序列级，杜绝窗口泄漏）
    ``stats.json`` —— 归一化统计量（**仅由训练集计算**）
    ``meta.json`` —— 数据集元信息（Git SHA、数据版本、滑窗配置、样本量）
    ``quality.json`` —— 数据质量检查结果
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .adapters import DatasetAdapter, SequenceData
from .quality import 检查项, 质检配置, check_sequence, check_split_leakage
from .windowing import WindowingConfig, build_windows, compute_normalization


@dataclass(frozen=True)
class DatasetConfig:
    """数据集构建配置（全部由 main() 显式给出）。"""

    output_dir: Path
    dataset_name: str
    windowing: WindowingConfig
    split_map: dict[str, str]
    git_sha: str
    data_version: str
    seed: int


def _concat(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {
        "x": np.concatenate([p["x"] for p in parts], axis=0),
        "y": np.concatenate([p["y"] for p in parts], axis=0),
        "time": np.concatenate([p["time"] for p in parts], axis=0),
        "sequence": np.concatenate([p["sequence"] for p in parts], axis=0),
        "terrain": np.concatenate([p["terrain"] for p in parts], axis=0),
    }


def build_dataset(
    adapter: DatasetAdapter,
    config: DatasetConfig,
    qc_config: 质检配置,
    verbose: bool = True,
) -> dict:
    """执行完整的数据集构建流程，返回摘要字典。"""
    metas = adapter.list_sequences()
    if not metas:
        raise RuntimeError("适配器未返回任何序列")

    missing = [m.sequence_id for m in metas if m.sequence_id not in config.split_map]
    unknown = [s for s in config.split_map if s not in {m.sequence_id for m in metas}]
    if missing or unknown:
        raise ValueError(f"划分表与序列不匹配：缺少 {missing}，多余 {unknown}")

    质检结果: list[检查项] = []
    per_split: dict[str, list[dict[str, np.ndarray]]] = {"train": [], "val": [], "test": []}
    windows_per_sequence: dict[str, int] = {}
    durations: dict[str, float] = {}

    for meta in metas:
        data: SequenceData = adapter.load_sequence(meta.sequence_id)
        质检结果.extend(check_sequence(data, qc_config))
        windows = build_windows(data, config.windowing)
        split = config.split_map[meta.sequence_id]
        per_split[split].append(
            {
                "x": windows["x"],
                "y": windows["y"],
                "time": windows["time"],
                "sequence": np.full(windows["x"].shape[0], meta.sequence_id),
                "terrain": np.full(windows["x"].shape[0], meta.terrain_id),
            }
        )
        windows_per_sequence[meta.sequence_id] = int(windows["x"].shape[0])
        durations[meta.sequence_id] = meta.duration
        if verbose:
            print(
                f"  序列 {meta.sequence_id:<28} 地形={meta.terrain_id:<12} "
                f"划分={split:<5} 样本={windows['x'].shape[0]:<6} "
                f"v_lat RMS={float(np.sqrt(np.mean(windows['y'][:, 0] ** 2))):.3f} "
                f"v_up RMS={float(np.sqrt(np.mean(windows['y'][:, 1] ** 2))):.3f}"
            )

    质检结果.extend(check_split_leakage(config.split_map, windows_per_sequence))

    out = Path(config.output_dir) / config.dataset_name
    out.mkdir(parents=True, exist_ok=True)

    stats: dict = {}
    counts: dict[str, int] = {}
    for split in ("train", "val", "test"):
        if not per_split[split]:
            raise RuntimeError(f"划分 {split} 为空")
        merged = _concat(per_split[split])
        np.savez_compressed(out / f"{split}.npz", **merged)
        counts[split] = int(merged["x"].shape[0])
        if split == "train":
            stats = compute_normalization(merged["x"])

    (out / "splits.json").write_text(
        json.dumps(config.split_map, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
    )
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    (out / "quality.json").write_text(
        json.dumps([item.to_dict() for item in 质检结果], ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
    )
    meta_out = {
        "dataset_name": config.dataset_name,
        "git_sha": config.git_sha,
        "data_version": config.data_version,
        "seed": config.seed,
        "windowing": asdict(config.windowing),
        "counts": counts,
        "sequence_durations": durations,
        "input_layout": "[ax, ay, az, wx, wy, wz, roll, pitch, yaw]",
        "label_layout": "[v_lat, v_up]",
    }
    (out / "meta.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")

    failed = [item for item in 质检结果 if item.状态 == "失败"]
    summary = {
        "dataset_dir": str(out),
        "counts": counts,
        "quality_failed": len(failed),
        "quality_total": len(质检结果),
        "stats": stats,
    }
    return summary
