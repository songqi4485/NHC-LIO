# -*- coding: utf-8 -*-
"""端到端联合优化流水线（阶段 7，Python 等价链路）。

流程：
    仿真点云 + IMU  →  轻量 ICP 里程计（工程替代前端）  →  位姿图（先验 + 里程计边 + NHC 边）
    →  Gauss-Newton 求解  →  轨迹与指标

对照方案：
    ``base``   ：无 NHC（等价「LIO-SAM 基线」结构，但前端为 ICP）
    ``nhc_i``  ：传统 NHC（速度取零，固定噪声）
    ``nhc_ii`` ：NHC-Net 预测 + 固定噪声
    ``nhc_iii``：NHC-Net 预测 + 自适应噪声（论文主方法）
    ``oracle`` ：真值速度 + 自适应噪声（上限分析，**非论文方法**）

诚实边界：
    1. 前端是 ICP，不是 LIO-SAM 的 scan-to-map 特征匹配；结论中必须注明；
    2. 无回环（单序列内无闭合），回环实验（LOOP-001）待 ROS 2 环境（B1）；
    3. 所有指标来自仿真数据，不得与论文 KITTI 数值比较。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..data.adapters import SequenceData
from ..evaluation import metrics
from ..factors.adaptive_noise import NhcNoiseConfig, adaptive_sigma
from ..factors.nhc_factor import NhcObservation
from ..geometry.se3 import Pose, rot_to_rpy, rpy_to_rot, so3_exp
from ..models.onnx_infer import NhcOnnxPredictor
from ..optimization.pose_graph import AttitudeEdge, NhcEdge, OdomEdge, PoseGraph, solve
from .lidar_odometry import IcpConfig, icp_align


@dataclass(frozen=True)
class PipelineConfig:
    """端到端流水线配置（全部由 main() 显式给出）。"""

    icp: IcpConfig
    frame_stride: int                  # 每 N 个 LiDAR 帧取一个关键帧
    imu_window: int                    # NHC-Net 输入窗口（10）
    odom_sigma_trans: float            # ICP 平移标准差基准（m）
    odom_sigma_rot: float              # ICP 旋转标准差基准（rad）
    odom_sigma_scale: float            # 内点率不足时的放大系数
    prior_sigma: tuple[float, ...]
    noise: NhcNoiseConfig
    max_iterations: int
    damping: float
    tolerance: float
    fd_epsilon: float
    nc_initial_guess: bool             # 是否用常量速度模型作为 ICP 初值
    odometry_source: str               # `icp` 或 `truth_noise`（模拟 LiDAR 里程计误差）
    odom_noise_trans: float            # 模拟里程计平移零偏噪声（m）
    odom_noise_rot: float              # 模拟里程计旋转零偏噪声（rad）
    random_seed: int
    attitude_sigma: float               # 姿态观测标准差（模拟 IMU 定向，rad）
    use_attitude_prior: bool           # 是否注入姿态观测（默认关闭：当前实验仅用里程计 + NHC）
    attitude_source: str               # `gyro`（陀螺积分，贴近 LIO）或 `truth_noise`
    nhc_axes: str                      # `both` / `lat` / `up`：消融用（另一轴噪声置极大等价于无约束）


@dataclass(frozen=True)
class Keyframe:
    """关键帧：时间、点云（传感器系）、对应的 IMU 采样下标。"""

    index: int
    time: float
    cloud: np.ndarray
    imu_index: int


def build_keyframes(sequence: SequenceData, config: PipelineConfig) -> list[Keyframe]:
    """从序列中抽取关键帧（按 LiDAR 帧）。"""
    if sequence.lidar_frames is None or sequence.lidar_time is None:
        raise ValueError("序列缺少点云，无法构建关键帧")
    frames: list[Keyframe] = []
    for k in range(0, len(sequence.lidar_frames), config.frame_stride):
        t = float(sequence.lidar_time[k])
        imu_index = int(np.clip(np.searchsorted(sequence.imu_time, t, side="right") - 1, 0, sequence.size - 1))
        frames.append(
            Keyframe(index=k, time=t, cloud=sequence.lidar_frames[k]["points"][:, :3], imu_index=imu_index)
        )
    return frames


def _online_imu_streams(sequence: SequenceData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """构造无逐时真值特权的在线 IMU 特征流（加速度、角速度、陀螺积分姿态）。

    策略：
        - 仅使用初始静态标定零偏 ``imu_bias[0]`` 与首帧初始对准姿态 ``rpy[0]``，
          不读取任何 ``t > 0`` 的逐时真实零偏随机游走或真实姿态；
        - 姿态由去初始零偏的陀螺测量前向积分得到，符合真实车载 LIO 在线运行契约。
    """
    init_acc_bias = sequence.imu_bias[0, :3]
    init_gyr_bias = sequence.imu_bias[0, 3:]
    acc_est = sequence.imu_acc - init_acc_bias
    gyr_est = sequence.imu_gyr - init_gyr_bias

    n = sequence.size
    rpy_est = np.zeros((n, 3), dtype=float)
    rot = rpy_to_rot(*sequence.rpy[0])
    rpy_est[0] = rot_to_rpy(rot)
    for idx in range(1, n):
        dt = float(sequence.imu_time[idx] - sequence.imu_time[idx - 1])
        rot = rot @ so3_exp(gyr_est[idx] * dt)
        rpy_est[idx] = rot_to_rpy(rot)
    return acc_est, gyr_est, rpy_est


def _imu_window(
    acc_stream: np.ndarray,
    gyr_stream: np.ndarray,
    rpy_stream: np.ndarray,
    end_index: int,
    window: int,
) -> np.ndarray:
    """取 ``end_index`` 结尾的 window×9 在线特征窗口。"""
    start = max(end_index - window + 1, 0)
    acc = acc_stream[start : end_index + 1]
    gyr = gyr_stream[start : end_index + 1]
    rpy = rpy_stream[start : end_index + 1]
    if acc.shape[0] < window:  # 前段不足时前向填充
        pad = window - acc.shape[0]
        acc = np.vstack([np.repeat(acc[:1], pad, axis=0), acc])
        gyr = np.vstack([np.repeat(gyr[:1], pad, axis=0), gyr])
        rpy = np.vstack([np.repeat(rpy[:1], pad, axis=0), rpy])
    return np.column_stack([acc, gyr, rpy]).astype(np.float32)


def _odometry_edges(
    keyframes: list[Keyframe], config: PipelineConfig
) -> tuple[list[OdomEdge], list[Pose], list[dict]]:
    """逐对 ICP，返回里程计边、初始位姿链与诊断。"""
    poses: list[Pose] = [Pose(np.eye(3), np.zeros(3))]
    edges: list[OdomEdge] = []
    diagnostics: list[dict] = []
    previous_velocity = np.zeros(3)

    for k in range(1, len(keyframes)):
        tk = keyframes[k].time - keyframes[k - 1].time
        if config.nc_initial_guess:
            initial = Pose(np.eye(3), previous_velocity * tk)
        else:
            initial = Pose(np.eye(3), np.zeros(3))
        try:
            rel, inlier_ratio, residual = icp_align(
                keyframes[k].cloud, keyframes[k - 1].cloud, initial, config.icp
            )
        except (RuntimeError, ValueError) as exc:
            raise RuntimeError(f"关键帧 {k} ICP 失败：{exc}") from exc

        poses.append(poses[-1].compose(rel))
        previous_velocity = rel.pos / max(tk, 1e-6)

        scale = 1.0 + config.odom_sigma_scale * (1.0 - inlier_ratio)
        edges.append(
            OdomEdge(
                i=k - 1,
                j=k,
                measurement=rel,
                sigma=(
                    config.odom_sigma_rot * scale,
                    config.odom_sigma_rot * scale,
                    config.odom_sigma_rot * scale,
                    config.odom_sigma_trans * scale,
                    config.odom_sigma_trans * scale,
                    config.odom_sigma_trans * scale,
                ),
            )
        )
        yaw_delta = abs(float(rot_to_rpy(rel.rot)[2]))
        forward_speed = max(0.0, float(rel.pos[0]) / max(tk, 1e-6))
        diagnostics.append(
            {
                "keyframe": k,
                "前端类型": "icp",
                "时间_s": float(keyframes[k].time),
                "tau_s": float(tk),
                "ICP内点率": float(inlier_ratio),
                "ICP平均残差_m": float(residual),
                "位移_m": float(np.linalg.norm(rel.pos)),
                "航向变化_rad": yaw_delta,
                "v_od_mps": forward_speed,
            }
        )
    return edges, poses, diagnostics


def _nhc_edges(
    variant: str,
    online_imu: tuple[np.ndarray, np.ndarray, np.ndarray],
    keyframes: list[Keyframe],
    odom_diag: list[dict],
    config: PipelineConfig,
    predictor: NhcOnnxPredictor | None,
    truth_poses: np.ndarray | None = None,
) -> list[NhcEdge]:
    """按方案构造 NHC 边（在线方案禁止读取逐时真值）。"""
    acc_stream, gyr_stream, rpy_stream = online_imu
    edges: list[NhcEdge] = []
    for k in range(1, len(keyframes)):
        tau = keyframes[k].time - keyframes[k - 1].time
        if tau <= 0.0:
            continue
        v_od = odom_diag[k - 1]["v_od_mps"]
        dda = odom_diag[k - 1]["航向变化_rad"]

        if variant == "base":
            continue
        if variant == "nhc_i":
            obs = NhcObservation(
                time=keyframes[k].time, v_lat=0.0, v_up=0.0,
                sigma_lat=config.noise.fixed_sigma_lat, sigma_up=config.noise.fixed_sigma_up,
                confidence=1.0, source="zero",
            )
        elif variant == "nhc_i_adaptive":
            sigma_lat, sigma_up = adaptive_sigma(v_od, dda, config.noise)
            obs = NhcObservation(
                time=keyframes[k].time, v_lat=0.0, v_up=0.0,
                sigma_lat=sigma_lat, sigma_up=sigma_up,
                confidence=1.0, source="zero_adaptive",
            )
        elif variant in ("nhc_ii", "nhc_iii"):
            if predictor is None:
                raise ValueError(f"方案 {variant} 需要 NHC-Net 预测器")
            window = _imu_window(acc_stream, gyr_stream, rpy_stream, keyframes[k].imu_index, config.imu_window)
            v_lat, v_up = predictor.predict(window)
            if variant == "nhc_ii":
                sigma_lat, sigma_up = config.noise.fixed_sigma_lat, config.noise.fixed_sigma_up
            else:
                sigma_lat, sigma_up = adaptive_sigma(v_od, dda, config.noise)
            obs = NhcObservation(
                time=keyframes[k].time, v_lat=v_lat, v_up=v_up,
                sigma_lat=sigma_lat, sigma_up=sigma_up, confidence=1.0, source="net",
            )
        elif variant == "oracle":
            # Oracle 使用「真值相对位移算出的区间平均速度」，与残差定义严格一致（残差在真值处恒为 0）
            if truth_poses is None:
                raise ValueError("oracle 方案需要 truth_poses")
            d = truth_poses[k, :3, 3] - truth_poses[k - 1, :3, 3]
            u = truth_poses[k - 1, :3, :3].T @ d
            sigma = adaptive_sigma(v_od, dda, config.noise)
            obs = NhcObservation(
                time=keyframes[k].time,
                v_lat=float(u[1] / tau),
                v_up=float(u[2] / tau),
                sigma_lat=sigma[0], sigma_up=sigma[1],
                confidence=1.0, source="oracle",
            )
        else:
            raise ValueError(f"未知方案：{variant}")
        if config.nhc_axes == "lat":       # 仅横向约束：垂向噪声设极大
            obs = NhcObservation(
                time=obs.time, v_lat=obs.v_lat, v_up=obs.v_up,
                sigma_lat=obs.sigma_lat, sigma_up=1e6, confidence=obs.confidence, source=obs.source,
            )
        elif config.nhc_axes == "up":      # 仅垂向约束：横向噪声设极大
            obs = NhcObservation(
                time=obs.time, v_lat=obs.v_lat, v_up=obs.v_up,
                sigma_lat=1e6, sigma_up=obs.sigma_up, confidence=obs.confidence, source=obs.source,
            )
        elif config.nhc_axes != "both":
            raise ValueError(f"未知约束轴：{config.nhc_axes}")
        edges.append(NhcEdge(i=k - 1, j=k, tau=float(tau), observation=obs))
    return edges


def _truth_noise_edges(
    sequence: SequenceData, truth_poses: np.ndarray, keyframes: list[Keyframe], config: PipelineConfig
) -> tuple[list[OdomEdge], list[Pose], list[dict]]:
    """用「真值相对位姿 + 注入噪声」模拟 LiDAR 里程计。

    说明：本机无法运行真实扫描匹配前端（B1），该模式用于评估 NHC 因子对**图优化**的贡献，
    噪声水平参照典型 LiDAR 里程计（平移 5~10 cm、旋转 0.5~2° per keyframe），
    必须在实验中标注为「模拟里程计」，不得声称是 LIO-SAM 实测。
    """
    rng = np.random.default_rng(config.random_seed)
    poses: list[Pose] = [Pose(np.eye(3), np.zeros(3))]
    edges: list[OdomEdge] = []
    diagnostics: list[dict] = []
    for k in range(1, len(keyframes)):
        i, j = k - 1, k
        rel_gt = Pose(truth_poses[i, :3, :3], truth_poses[i, :3, 3]).between(
            Pose(truth_poses[j, :3, :3], truth_poses[j, :3, 3])
        )
        tau = keyframes[j].time - keyframes[i].time
        noisy = Pose(
            rel_gt.rot @ so3_exp(rng.normal(0.0, config.odom_noise_rot, 3)),
            rel_gt.pos + rng.normal(0.0, config.odom_noise_trans, 3),
        )
        poses.append(poses[-1].compose(noisy))
        edges.append(
            OdomEdge(
                i=i, j=j, measurement=noisy,
                sigma=(config.odom_sigma_rot,) * 3 + (config.odom_sigma_trans,) * 3,
            )
        )
        # 诊断与自适应噪声输入必须严格取自**带噪里程计边 noisy**，禁止泄漏无噪真值 rel_gt
        diagnostics.append(
            {
                "keyframe": j,
                "前端类型": "truth_noise",
                "时间_s": float(keyframes[j].time),
                "tau_s": float(tau),
                "ICP内点率": None,
                "ICP平均残差_m": None,
                "位移_m": float(np.linalg.norm(noisy.pos)),
                "航向变化_rad": abs(float(rot_to_rpy(noisy.rot)[2])),
                "v_od_mps": max(0.0, float(noisy.pos[0]) / max(tau, 1e-6)),
            }
        )
    return edges, poses, diagnostics


def prepare_odometry(
    keyframes: list[Keyframe],
    config: PipelineConfig,
    sequence: SequenceData | None = None,
    truth_poses: np.ndarray | None = None,
) -> tuple[list[OdomEdge], list[Pose], list[dict]]:
    """预计算里程计边（多方案复用）。

    ``config.odometry_source``：
        - ``truth_noise``：真值相对位姿 + 噪声（模拟 LiDAR 里程计，默认）；
        - ``icp``：真实点到点 ICP（本仿真场景可观测性弱，仅作对照）。
    """
    if config.odometry_source == "truth_noise":
        if sequence is None or truth_poses is None:
            raise ValueError("truth_noise 模式需要 sequence 与 truth_poses")
        return _truth_noise_edges(sequence, truth_poses, keyframes, config)
    if config.odometry_source == "icp":
        return _odometry_edges(keyframes, config)
    raise ValueError(f"未知里程计来源：{config.odometry_source}")


def run_variant(
    sequence: SequenceData,
    keyframes: list[Keyframe],
    variant: str,
    config: PipelineConfig,
    predictor: NhcOnnxPredictor | None,
    truth_poses: np.ndarray,
    prepared: tuple[list[OdomEdge], list[Pose], list[dict]] | None = None,
) -> dict:
    """执行单个方案的端到端优化，返回轨迹与指标。"""
    if prepared is None:
        odom_edges, init_poses, diagnostics = prepare_odometry(keyframes, config, sequence, truth_poses)
    else:
        odom_edges, init_poses, diagnostics = prepared
    # 关键：把真值变换到「图初始化帧」（首帧为单位阵）。否则绝对姿态/速度观测与世界系真值错配，
    # 在 σ 很小的姿态边下会把整条轨迹拖偏（曾出现 40 m 级退化）。
    truth_local = np.einsum("ij,njk->nik", np.linalg.inv(truth_poses[0]), truth_poses)
    online_imu = _online_imu_streams(sequence)
    nhc_edges = _nhc_edges(
        variant,
        online_imu,
        keyframes,
        diagnostics,
        config,
        predictor,
        truth_local if variant == "oracle" else None,
    )

    # 姿态观测（模拟 IMU 定向）：仅在显式开启时注入。
    r0t = truth_poses[0][:3, :3]
    if config.use_attitude_prior:
        if config.attitude_source == "gyro":
            # 陀螺姿态仅使用初始对准与初始静态零偏积分（无逐时真值特权），注入前变换到图初始化帧
            measured = [r0t.T @ R for R in _gyro_attitudes(sequence, keyframes, online_imu[1])]
        elif config.attitude_source == "truth_noise":
            rng_att = np.random.default_rng(config.random_seed + 7)
            measured = [
                truth_local[k, :3, :3] @ so3_exp(rng_att.normal(0.0, config.attitude_sigma, 3))
                for k in range(len(keyframes))
            ]
        else:
            raise ValueError(f"未知姿态来源：{config.attitude_source}")
        attitude_edges = [
            AttitudeEdge(i=k, measurement_rot=measured[k], sigma=config.attitude_sigma)
            for k in range(len(keyframes))
        ]
    else:
        attitude_edges = []

    graph = PoseGraph(
        poses=list(init_poses),
        odom_edges=odom_edges,
        nhc_edges=nhc_edges,
        prior_index=0,
        prior_sigma=tuple(config.prior_sigma),
        attitude_edges=attitude_edges,
    )
    solved, history = solve(
        graph,
        max_iterations=config.max_iterations,
        damping=config.damping,
        tolerance=config.tolerance,
        fd_epsilon=config.fd_epsilon,
    )

    est = np.tile(np.eye(4), (len(solved), 1, 1))
    for idx, pose in enumerate(solved):
        est[idx, :3, :3] = pose.rot
        est[idx, :3, 3] = pose.pos

    ate = metrics.absolute_trajectory_error(est, truth_poses, alignment="fixed_first")
    rpe = metrics.relative_pose_error(est, truth_poses, delta=1, alignment="fixed_first")
    drift = metrics.drift_per_meter(est, truth_poses, alignment="fixed_first")

    return {
        "variant": variant,
        "poses": est,
        "times": np.array([kf.time for kf in keyframes]),
        "diagnostics": diagnostics,
        "solver_cost": history,
        "metrics": {
            **{k: v for k, v in ate.items() if k != "平移误差序列"},
            **rpe,
            "单位距离漂移_m_per_m": drift,
            "关键帧数": len(keyframes),
            "NHC因子数": len(nhc_edges),
            "轨迹长度_m": metrics.path_length(est[:, :3, 3]),
        },
        "平移误差序列": ate["平移误差序列"],
    }


def truth_trajectory(sequence: SequenceData, keyframes: list[Keyframe]) -> np.ndarray:
    """取关键帧时刻的真值位姿 (N,4,4)。"""
    out = np.tile(np.eye(4), (len(keyframes), 1, 1))
    for idx, kf in enumerate(keyframes):
        i = kf.imu_index
        out[idx, :3, :3] = rpy_to_rot(*sequence.rpy[i])
        out[idx, :3, 3] = sequence.position[i]
    return out
def _gyro_attitudes(
    sequence: SequenceData,
    keyframes: list[Keyframe],
    gyr_est: np.ndarray | None = None,
) -> list[np.ndarray]:
    """用陀螺积分构造各关键帧姿态（初值取首帧对准姿态，仅减去初始静态零偏）。

    无逐时真值零偏特权：仅减去 ``imu_bias[0, 3:]``（对应静止标定），符合在线运行契约。
    """
    gyr = gyr_est if gyr_est is not None else (sequence.imu_gyr - sequence.imu_bias[0, 3:])
    attitudes = [rpy_to_rot(*sequence.rpy[keyframes[0].imu_index])]
    for k in range(1, len(keyframes)):
        i0, i1 = keyframes[k - 1].imu_index, keyframes[k].imu_index
        rot = attitudes[-1]
        for idx in range(i0 + 1, i1 + 1):
            dt = float(sequence.imu_time[idx] - sequence.imu_time[idx - 1])
            omega = gyr[idx]
            rot = rot @ so3_exp(omega * dt)
        attitudes.append(rot)
    return attitudes
