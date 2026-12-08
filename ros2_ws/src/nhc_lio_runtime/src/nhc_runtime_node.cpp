// NHC-LIO 运行时节点（第一阶段：工程骨架）
//
// 职责（后续阶段逐步实现）：
//   1. 订阅 /imu/data 与 lio_sam/mapping/odometry_incremental，维护长度 >= W 的去偏置 IMU 滑动窗口；
//   2. 调用 ONNX Runtime 推理 NHC-Net，得到体坐标系速度 (v_lat, v_up)；
//   3. 计算自适应噪声 sigma = clip(sigma_min + v_od*|dda|*S_Y, sigma_min, sigma_max)；
//   4. 发布 nhc_lio_interfaces/NhcObservation，供 lio_sam_mapOptimization 构建 NHC 因子。
//
// 参数强约束：
//   所有参数由 scripts/run_experiment.py 的 main() 生成 params_resolved.yaml 后注入，
//   本节点只声明参数名与类型，**不设置任何默认值**；缺失即启动失败，杜绝隐藏实验参数。

#include <chrono>
#include <memory>
#include <string>

#include "nav_msgs/msg/odometry.hpp"
#include "nhc_lio_interfaces/msg/nhc_observation.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/imu.hpp"

namespace nhc_lio
{

class NhcRuntimeNode : public rclcpp::Node
{
public:
  explicit NhcRuntimeNode(const rclcpp::NodeOptions & options)
  : rclcpp::Node("nhc_lio_runtime", options)
  {
    // ---- 参数声明：仅声明类型，不提供默认值 ----
    declare_parameter<int>("nhc_window_size");
    declare_parameter<double>("nhc_sigma_min");
    declare_parameter<double>("nhc_sigma_max");
    declare_parameter<double>("nhc_scale_y");
    declare_parameter<std::string>("nhc_model_path");
    declare_parameter<std::string>("nhc_imu_topic");
    declare_parameter<std::string>("nhc_odom_topic");
    declare_parameter<std::string>("nhc_observation_topic");

    // ---- 发布器：NHC 观测（骨架阶段不产生数据，仅建通道）----
    observation_publisher_ =
      create_publisher<nhc_lio_interfaces::msg::NhcObservation>("nhc/observation", 10);

    RCLCPP_INFO(get_logger(), "NHC-LIO 运行时节点已启动（骨架版）");
    RCLCPP_INFO(
      get_logger(),
      "当前为第一阶段骨架：IMU 滑窗、零偏补偿与 ONNX 推理尚未接入，"
      "因此不会发布任何 NhcObservation，LIO-SAM 侧将退化为纯 LIO 模式。");
  }

private:
  rclcpp::Publisher<nhc_lio_interfaces::msg::NhcObservation>::SharedPtr observation_publisher_;
};

}  // namespace nhc_lio

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);

  rclcpp::NodeOptions options;
  options.use_intra_process_comms(true);

  auto node = std::make_shared<nhc_lio::NhcRuntimeNode>(options);
  rclcpp::spin(node);

  rclcpp::shutdown();
  return 0;
}
