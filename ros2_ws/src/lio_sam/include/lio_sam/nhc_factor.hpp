// NHC 因子（GTSAM 自定义二元因子，阶段 6）
//
// 论文式 (13)~(15)：残差 r_v = (1/t_ij)·[R_i^T (p_j − p_i)]_{lat,up} − v^{net}_{lat,up}
//
// 状态：两个相邻关键帧位姿 X(i)、X(j)（gtsam::Pose3）。
// 观测：NHC 伪观测 (v_lat, v_up)（m/s）与自适应噪声 (σ_lat, σ_up)（m/s，标准差）。
//
// 雅可比策略（重要）：
//   本机无 ROS 2 / GTSAM 环境（阻塞 B1），无法编译并对照 GTSAM 的数值导数，
//   因此 C++ 侧默认使用**内部中心差分**计算雅可比（与 Python 侧解析式的数学定义一致），
//   解析雅可比已在 Python 中实现并通过有限差分校验（最大误差 <1e-5，见
//   tests/python/test_nhc_factor.py）。环境就绪后应：先用 GTSAM `numericalDerivative`
//   对照本文件的数值雅可比，再替换为解析式并复核（差异追踪表 T-02）。
//
// 注意：本文件为**新增文件**，不修改任何上游文件；上游快照校验和不受影响。

#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include <Eigen/Core>
#include <gtsam/base/Matrix.h>
#include <gtsam/base/Vector.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/nonlinear/NonlinearFactor.h>

namespace nhc_lio
{

class NhcFactor : public gtsam::NoiseModelFactor2<gtsam::Pose3, gtsam::Pose3>
{
public:
  NhcFactor(
    gtsam::Key key_i, gtsam::Key key_j,
    double tau_s, double v_lat, double v_up,
    const gtsam::SharedNoiseModel & noise,
    double fd_step)
  : gtsam::NoiseModelFactor2<gtsam::Pose3, gtsam::Pose3>(noise, key_i, key_j),
    tau_s_(tau_s), v_lat_(v_lat), v_up_(v_up), fd_step_(fd_step)
  {
    if (!(tau_s_ > 0.0)) {
      throw std::invalid_argument("NHC 因子的时间间隔必须为正");
    }
    if (!std::isfinite(v_lat_) || !std::isfinite(v_up_)) {
      throw std::invalid_argument("NHC 观测速度必须有限");
    }
    if (!(fd_step_ > 0.0)) {
      throw std::invalid_argument("有限差分步长必须为正");
    }
  }

  /// 2 维残差（横向、垂向）
  gtsam::Vector evaluateError(
    const gtsam::Pose3 & pose_i, const gtsam::Pose3 & pose_j,
    gtsam::OptionalMatrixType H_i = nullptr,
    gtsam::OptionalMatrixType H_j = nullptr) const override
  {
    const gtsam::Vector2 r = residual(pose_i, pose_j);
    if (H_i) {
      *H_i = gtsam::Matrix(2, 6);
      for (int k = 0; k < 6; ++k) {
        gtsam::Vector6 d = gtsam::Vector6::Zero();
        d[k] = fd_step_;
        const gtsam::Vector2 plus = residual(pose_i.retract(d), pose_j);
        const gtsam::Vector2 minus = residual(pose_i.retract(-d), pose_j);
        H_i->col(k) = (plus - minus) / (2.0 * fd_step_);
      }
    }
    if (H_j) {
      *H_j = gtsam::Matrix(2, 6);
      for (int k = 0; k < 6; ++k) {
        gtsam::Vector6 d = gtsam::Vector6::Zero();
        d[k] = fd_step_;
        const gtsam::Vector2 plus = residual(pose_i, pose_j.retract(d));
        const gtsam::Vector2 minus = residual(pose_i, pose_j.retract(-d));
        H_j->col(k) = (plus - minus) / (2.0 * fd_step_);
      }
    }
    return r;
  }

  /// 仅残差（供调试与单元测试直接调用）
  gtsam::Vector2 residual(const gtsam::Pose3 & pose_i, const gtsam::Pose3 & pose_j) const
  {
    const gtsam::Point3 d = pose_j.translation() - pose_i.translation();
    const gtsam::Point3 u = pose_i.rotation().unrotate(d);   // R_i^T d
    const double predicted_lat = u.y() / tau_s_;
    const double predicted_up = u.z() / tau_s_;
    return gtsam::Vector2(predicted_lat - v_lat_, predicted_up - v_up_);
  }

  /// 观测摘要（中文日志用）
  std::string summary() const
  {
    char buffer[256];
    std::snprintf(
      buffer, sizeof(buffer),
      "NHC 因子：τ=%.4f s，v_lat=%.4f m/s，v_up=%.4f m/s", tau_s_, v_lat_, v_up_);
    return std::string(buffer);
  }

private:
  double tau_s_;
  double v_lat_;
  double v_up_;
  double fd_step_;
};

}  // namespace nhc_lio
