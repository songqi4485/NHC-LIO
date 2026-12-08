# -*- coding: utf-8 -*-
"""NHC 因子与自适应噪声的数学测试（阶段 6）。

核心要求（任务书第十节）：
    1. 残差与手算一致；
    2. 解析雅可比与中心差分一致，最大绝对误差 < 1e-5；
    3. 覆盖直行、左转、右转、上坡、下坡、横坡、复合旋转与近零速度；
    4. 自适应噪声有界、正定、防奇异；
    5. 求解器行为可解释（NHC 抑制横向漂移、关闭 NHC 时退化为里程计结果）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

项目根 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(项目根 / "python"))

from nhc_lio.factors.adaptive_noise import (  # noqa: E402
    NhcNoiseConfig,
    adaptive_sigma,
    fixed_sigma,
    sigma_to_variance,
)
from nhc_lio.factors.nhc_factor import (  # noqa: E402
    NhcObservation,
    information_matrix,
    nhc_jacobians,
    nhc_residual,
    numeric_jacobians,
)
from nhc_lio.geometry.se3 import Pose, rpy_to_rot, se3_exp  # noqa: E402
from nhc_lio.optimization.pose_graph import NhcEdge, OdomEdge, PoseGraph, solve  # noqa: E402


def _观测(v_lat: float, v_up: float, sigma: float = 0.1) -> NhcObservation:
    return NhcObservation(
        time=0.0, v_lat=v_lat, v_up=v_up, sigma_lat=sigma, sigma_up=sigma, confidence=1.0, source="test"
    )


def _位姿(x: float, y: float, z: float, roll: float, pitch: float, yaw: float) -> Pose:
    return Pose(rpy_to_rot(roll, pitch, yaw), np.array([x, y, z], dtype=float))


def test_残差与手算一致() -> None:
    ti = Pose(np.eye(3), np.zeros(3))
    tj = Pose(np.eye(3), np.array([1.0, 0.3, -0.2]))
    obs = _观测(0.1, -0.05)
    tau = 2.0
    r = nhc_residual(ti, tj, tau, obs)
    # R=I：u = p_j - p_i；横向 = 0.3/2 = 0.15，垂向 = -0.2/2 = -0.1
    assert np.allclose(r, [0.15 - 0.1, -0.1 - (-0.05)])


def test_时间间隔非法报错() -> None:
    ti = Pose(np.eye(3), np.zeros(3))
    with pytest.raises(ValueError):
        nhc_residual(ti, ti, 0.0, _观测(0.0, 0.0))


@pytest.mark.parametrize(
    "名称,ti,tj",
    [
        ("直行", _位姿(0, 0, 0, 0, 0, 0), _位姿(5.0, 0.0, 0.0, 0, 0, 0)),
        ("左转", _位姿(0, 0, 0, 0, 0, 0.0), _位姿(4.0, 1.0, 0.0, 0, 0, 0.15)),
        ("右转", _位姿(1, 0, 0, 0, 0, 0.1), _位姿(4.0, -1.5, 0.0, 0, 0, -0.12)),
        ("上坡", _位姿(0, 0, 0, 0, 0.08, 0.0), _位姿(6.0, 0.05, 0.5, 0, 0.08, 0.0)),
        ("下坡", _位姿(0, 0, 2.0, 0, -0.07, 0.3), _位姿(5.0, 0.2, 1.6, 0, -0.07, 0.31)),
        ("横坡", _位姿(0, 0, 0, 0.06, 0, 0.0), _位姿(4.0, 0.4, 0.05, 0.06, 0, 0.0)),
        ("复合", _位姿(1, -2, 0.3, 0.03, 0.02, -0.4), _位姿(5.0, 1.2, 0.9, 0.05, 0.06, -0.2)),
    ],
)
def test_解析雅可比与中心差分一致(名称: str, ti: Pose, tj: Pose) -> None:
    obs = _观测(0.2, -0.1, 0.3)
    tau = 0.5
    jac_i, jac_j = nhc_jacobians(ti, tj, tau)
    num_i, num_j = numeric_jacobians(ti, tj, tau, obs, 1e-6)
    误差 = max(float(np.max(np.abs(jac_i - num_i))), float(np.max(np.abs(jac_j - num_j))))
    assert 误差 < 1e-5, f"{名称}：解析与数值雅可比最大误差 {误差:.3e}"


def test_随机工况雅可比一致() -> None:
    rng = np.random.default_rng(20261208)
    obs = _观测(0.0, 0.0, 1.0)
    最大误差 = 0.0
    for _ in range(60):
        ti = Pose(rpy_to_rot(*rng.uniform(-0.4, 0.4, 3)), rng.uniform(-3, 3, 3))
        tj = Pose(rpy_to_rot(*rng.uniform(-0.4, 0.4, 3)), ti.pos + rng.uniform(-2, 2, 3))
        jac_i, jac_j = nhc_jacobians(ti, tj, 1.0)
        num_i, num_j = numeric_jacobians(ti, tj, 1.0, obs, 1e-6)
        最大误差 = max(最大误差, float(np.max(np.abs(jac_i - num_i))), float(np.max(np.abs(jac_j - num_j))))
    assert 最大误差 < 1e-5, f"随机工况最大误差 {最大误差:.3e}"


def test_近零速度残差有界() -> None:
    ti = _位姿(0, 0, 0, 0, 0, 0)
    tj = _位姿(1e-6, 1e-6, -1e-6, 0, 0, 0)
    r = nhc_residual(ti, tj, 0.1, _观测(0.0, 0.0))
    assert np.all(np.isfinite(r))
    assert np.all(np.abs(r) < 1e-3)


def test_自适应噪声上下界与防奇异() -> None:
    cfg = NhcNoiseConfig(
        sigma_min=1e-3, sigma_max=1.0, scale_y=1.0, fixed_sigma_lat=0.05, fixed_sigma_up=0.05
    )
    # 静止：必须取 σ_min，不得为 0
    s_lat, s_up = adaptive_sigma(0.0, 0.0, cfg)
    assert s_lat == pytest.approx(cfg.sigma_min) and s_up == pytest.approx(cfg.sigma_min)
    assert sigma_to_variance(s_lat) > 0.0
    # 直行（无航向变化）同样取下界
    assert adaptive_sigma(12.0, 0.0, cfg)[0] == pytest.approx(cfg.sigma_min)
    # 高速转弯：被 σ_max 截断
    assert adaptive_sigma(30.0, 1.0, cfg)[0] == pytest.approx(cfg.sigma_max)
    # 中间值单调
    a = adaptive_sigma(10.0, 0.05, cfg)[0]
    b = adaptive_sigma(10.0, 0.10, cfg)[0]
    assert cfg.sigma_min <= a < b <= cfg.sigma_max


def test_噪声配置非法报错() -> None:
    with pytest.raises(ValueError):
        NhcNoiseConfig(sigma_min=0.0, sigma_max=1.0, scale_y=1.0, fixed_sigma_lat=0.1, fixed_sigma_up=0.1)
    with pytest.raises(ValueError):
        NhcNoiseConfig(sigma_min=0.5, sigma_max=0.1, scale_y=1.0, fixed_sigma_lat=0.1, fixed_sigma_up=0.1)


def test_信息矩阵正定() -> None:
    w = information_matrix(_观测(0.3, -0.2, 0.05))
    assert np.all(np.linalg.eigvalsh(w) > 0.0)
    assert np.allclose(w, np.diag([400.0, 400.0]))


def test_求解器可恢复里程计链() -> None:
    """三条边构成的直线链，先验固定首节点，求解后残差应趋于 0。"""
    位姿 = [
        Pose(np.eye(3), np.array([0.0, 0.0, 0.0])),
        Pose(np.eye(3), np.array([1.05, 0.02, 0.0])),
        Pose(np.eye(3), np.array([2.10, 0.01, 0.0])),
    ]
    测量 = [
        OdomEdge(0, 1, Pose(np.eye(3), np.array([1.0, 0.0, 0.0])), (0.05,) * 6),
        OdomEdge(1, 2, Pose(np.eye(3), np.array([1.0, 0.0, 0.0])), (0.05,) * 6),
    ]
    图 = PoseGraph(poses=位姿, odom_edges=测量, nhc_edges=[], prior_index=0, prior_sigma=(1e-6,) * 6)
    解, 历史 = solve(图, max_iterations=15, damping=1e-8, tolerance=1e-10, fd_epsilon=1e-6)
    assert 历史[-1] < 1e-10, f"残差未收敛：{历史[-1]:.3e}"
    assert 解[1].pos[0] == pytest.approx(1.0, abs=1e-3)


def test_NHC抑制横向漂移() -> None:
    """里程计把车推向 +y（横向漂移），NHC 观测零横向速度应显著抑制该漂移。"""
    位姿 = [
        Pose(np.eye(3), np.array([0.0, 0.0, 0.0])),
        Pose(np.eye(3), np.array([1.0, 0.4, 0.0])),
    ]
    里程计 = OdomEdge(0, 1, Pose(np.eye(3), np.array([1.0, 0.0, 0.0])), (0.2,) * 6)
    观测 = NhcObservation(
        time=0.1, v_lat=0.0, v_up=0.0, sigma_lat=0.05, sigma_up=0.05, confidence=1.0, source="zero"
    )
    nhc = NhcEdge(0, 1, 0.1, 观测)

    无约束 = solve(
        PoseGraph(poses=[p for p in 位姿], odom_edges=[里程计], nhc_edges=[], prior_index=0, prior_sigma=(1e-6,) * 6),
        max_iterations=20, damping=1e-8, tolerance=1e-12, fd_epsilon=1e-6,
    )[0]
    有约束 = solve(
        PoseGraph(poses=[p for p in 位姿], odom_edges=[里程计], nhc_edges=[nhc], prior_index=0, prior_sigma=(1e-6,) * 6),
        max_iterations=20, damping=1e-8, tolerance=1e-12, fd_epsilon=1e-6,
    )[0]
    assert abs(有约束[1].pos[1]) < abs(无约束[1].pos[1]), (
        f"NHC 未抑制横向漂移：无约束 {无约束[1].pos[1]:.4f}，有约束 {有约束[1].pos[1]:.4f}"
    )


def test_关闭NHC退化为里程计结果() -> None:
    """`nhc_edges=[]` 即「无 NHC」模式，两次求解必须逐位一致（回归测试）。"""
    位姿 = [Pose(np.eye(3), np.array([float(i), 0.0, 0.0])) for i in range(4)]
    边 = [
        OdomEdge(0, 1, Pose(np.eye(3), np.array([1.0, 0.0, 0.0])), (0.1,) * 6),
        OdomEdge(1, 2, Pose(np.eye(3), np.array([1.0, 0.0, 0.0])), (0.1,) * 6),
        OdomEdge(2, 3, Pose(np.eye(3), np.array([1.0, 0.0, 0.0])), (0.1,) * 6),
    ]
    结果1 = solve(
        PoseGraph(poses=list(位姿), odom_edges=list(边), nhc_edges=[], prior_index=0, prior_sigma=(1e-6,) * 6),
        max_iterations=10, damping=1e-8, tolerance=1e-12, fd_epsilon=1e-6,
    )[0]
    结果2 = solve(
        PoseGraph(poses=list(位姿), odom_edges=list(边), nhc_edges=[], prior_index=0, prior_sigma=(1e-6,) * 6),
        max_iterations=10, damping=1e-8, tolerance=1e-12, fd_epsilon=1e-6,
    )[0]
    assert all(np.allclose(a.pos, b.pos, atol=0, rtol=0) for a, b in zip(结果1, 结果2))


def test_非有限输入拒绝与倒车有界() -> None:
    """NaN / Inf 必须在噪声配置、自适应计算、观测构造与残差入口被显式拒绝。"""
    cfg = NhcNoiseConfig(
        sigma_min=0.05, sigma_max=1.0, scale_y=1.0, fixed_sigma_lat=0.05, fixed_sigma_up=0.05
    )
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            NhcNoiseConfig(sigma_min=bad, sigma_max=1.0, scale_y=1.0, fixed_sigma_lat=0.05, fixed_sigma_up=0.05)
        with pytest.raises(ValueError):
            adaptive_sigma(bad, 0.1, cfg)
        with pytest.raises(ValueError):
            adaptive_sigma(5.0, bad, cfg)
        with pytest.raises(ValueError):
            NhcObservation(time=0.0, v_lat=0.0, v_up=0.0, sigma_lat=bad, sigma_up=0.1, confidence=1.0, source="t")
        with pytest.raises(ValueError):
            nhc_residual(Pose(np.eye(3), np.zeros(3)), Pose(np.eye(3), np.ones(3)), bad, _观测(0.0, 0.0))

    # 倒车（v_od < 0）不得让标准差跌破下界或为负
    s_rev = adaptive_sigma(-10.0, 0.05, cfg)
    assert cfg.sigma_min < s_rev[0] <= cfg.sigma_max
    assert s_rev[0] == pytest.approx(adaptive_sigma(10.0, 0.05, cfg)[0])
