# -*- coding: utf-8 -*-
"""姿态边回归测试（阶段 7 修复项）：验证姿态观测在「图初始化帧」下可解且不拖动位置。

背景：曾因把世界系真值姿态直接注入以首帧为单位阵的图，导致 σ 很小的姿态边与先验冲突，
整条轨迹被拖偏（ATE 从 2.3 m 恶化到 40 m 量级）。本测试锁定正确语义，防止回归。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

项目根 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(项目根 / "python"))

from nhc_lio.geometry.se3 import Pose, rot_to_rpy, so3_exp  # noqa: E402
from nhc_lio.optimization.pose_graph import AttitudeEdge, PoseGraph, solve  # noqa: E402


def test_姿态边可解且不改变平移() -> None:
    p0 = Pose(np.eye(3), np.zeros(3))
    p1 = Pose(np.eye(3), np.array([1.0, 0.0, 0.0]))
    yaw_target = 0.05
    graph = PoseGraph(
        poses=[p0, p1],
        odom_edges=[],
        nhc_edges=[],
        prior_index=0,
        prior_sigma=(1e-6,) * 6,
        attitude_edges=[
            AttitudeEdge(i=0, measurement_rot=np.eye(3), sigma=0.02),
            AttitudeEdge(i=1, measurement_rot=so3_exp(np.array([0.0, 0.0, yaw_target])), sigma=0.02),
        ],
    )
    solved, history = solve(graph, max_iterations=20, damping=1e-6, tolerance=1e-10, fd_epsilon=1e-6)
    assert history[-1] < 1e-8, f"姿态边未收敛：{history[-1]:.3e}"
    assert abs(rot_to_rpy(solved[0].rot)[2]) < 1e-6
    assert abs(rot_to_rpy(solved[1].rot)[2] - yaw_target) < 1e-3
    # 姿态约束不应把位置拖走
    assert np.allclose(solved[1].pos, np.array([1.0, 0.0, 0.0]), atol=1e-6)


def test_世界系姿态注入会造成冲突_说明必须变换到初始化帧() -> None:
    """反例：把世界系姿态（yaw=0.3）注入以单位阵初始化的图，与强先验冲突 → 残差不可忽略。"""
    p0 = Pose(np.eye(3), np.zeros(3))
    graph = PoseGraph(
        poses=[p0],
        odom_edges=[],
        nhc_edges=[],
        prior_index=0,
        prior_sigma=(1e-6,) * 6,
        attitude_edges=[AttitudeEdge(i=0, measurement_rot=so3_exp(np.array([0.0, 0.0, 0.3])), sigma=0.02)],
    )
    solved, history = solve(graph, max_iterations=20, damping=1e-6, tolerance=1e-10, fd_epsilon=1e-6)
    # 先验权重 1e12 远大于姿态 2500，位姿不会被拉走，但代价函数残留冲突
    assert history[-1] > 1.0, "冲突场景应留下可观测的残差（用于诊断）"
    assert abs(rot_to_rpy(solved[0].rot)[2]) < 1e-3


def test_在线估计对逐时真值修改保持不变() -> None:
    """篡改 t>0 的真值姿态、零偏随机游走、位置与速度，在线方案估计位姿必须逐位一致。"""
    from nhc_lio.data.adapters import SequenceData, SequenceMetadata
    from nhc_lio.factors.adaptive_noise import NhcNoiseConfig
    from nhc_lio.pipeline.e2e import PipelineConfig, build_keyframes, prepare_odometry, run_variant, truth_trajectory
    from nhc_lio.pipeline.lidar_odometry import IcpConfig

    n_imu = 60
    t_imu = np.arange(n_imu, dtype=float) * 0.005
    t_lidar = np.array([0.0, 0.1, 0.2], dtype=float)
    dummy_frames = [{"points": np.zeros((10, 4), dtype=np.float32), "ring": np.zeros(10, np.uint16), "rel_time": np.zeros(10, np.float32)} for _ in range(3)]
    meta = SequenceMetadata(
        sequence_id="UT-ISO", source="simulation", terrain_id="flat", route_id="straight",
        seed=1, imu_rate_hz=200.0, lidar_rate_hz=10.0, start_time=0.0, duration=0.3,
        git_sha="test", data_version="v1",
    )
    acc = np.tile(np.array([0.0, 0.0, 9.81]), (n_imu, 1))
    gyr = np.tile(np.array([0.0, 0.0, 0.05]), (n_imu, 1))
    bias = np.tile(np.array([0.01, -0.01, 0.02, 0.001, 0.0, -0.001]), (n_imu, 1))
    rpy = np.column_stack([np.zeros(n_imu), np.zeros(n_imu), 0.05 * t_imu])
    pos = np.column_stack([10.0 * t_imu, np.zeros(n_imu), np.zeros(n_imu)])
    vel = np.tile(np.array([10.0, 0.0, 0.0]), (n_imu, 1))

    seq_a = SequenceData(
        metadata=meta, imu_time=t_imu, imu_acc=acc, imu_gyr=gyr, imu_bias=bias,
        rpy=rpy, position=pos, velocity_body=vel, v_lat=vel[:, 1], v_up=vel[:, 2],
        lidar_time=t_lidar, lidar_frames=dummy_frames,
    )
    # 篡改所有 t > 0 的真值字段（仅保留初始标定 bias[0] 与首帧对准 rpy[0]）
    bias_b = bias.copy()
    bias_b[1:] += 5.0
    rpy_b = rpy.copy()
    rpy_b[1:] += 1.2
    vel_b = vel.copy()
    vel_b[:] = 99.0
    seq_b = SequenceData(
        metadata=meta, imu_time=t_imu, imu_acc=acc, imu_gyr=gyr, imu_bias=bias_b,
        rpy=rpy_b, position=pos, velocity_body=vel_b, v_lat=vel_b[:, 1], v_up=vel_b[:, 2],
        lidar_time=t_lidar, lidar_frames=dummy_frames,
    )

    cfg = PipelineConfig(
        icp=IcpConfig(0.8, 10, 1.0, 5, 1e-4), frame_stride=1, imu_window=10,
        odom_sigma_trans=0.08, odom_sigma_rot=0.02, odom_sigma_scale=2.0,
        prior_sigma=(1e-6,) * 6, noise=NhcNoiseConfig(0.05, 1.0, 1.0, 0.05, 0.05),
        max_iterations=10, damping=1e-6, tolerance=1e-8, fd_epsilon=1e-6,
        nc_initial_guess=True, odometry_source="truth_noise", odom_noise_trans=0.05,
        odom_noise_rot=0.005, random_seed=7, attitude_sigma=0.02,
        use_attitude_prior=True, attitude_source="gyro", nhc_axes="both",
    )
    kf_a = build_keyframes(seq_a, cfg)
    truth_a = truth_trajectory(seq_a, kf_a)
    prepared = prepare_odometry(kf_a, cfg, seq_a, truth_a)

    # 确认 truth_noise 诊断来自带噪边而非无噪真值，且不伪报 ICP 内点率
    assert prepared[2][0]["ICP内点率"] is None
    assert prepared[2][0]["前端类型"] == "truth_noise"

    res_a = run_variant(seq_a, kf_a, "nhc_i_adaptive", cfg, None, truth_a, prepared=prepared)
    res_b = run_variant(seq_b, kf_a, "nhc_i_adaptive", cfg, None, truth_a, prepared=prepared)
    assert np.allclose(res_a["poses"], res_b["poses"], atol=0.0, rtol=0.0)
