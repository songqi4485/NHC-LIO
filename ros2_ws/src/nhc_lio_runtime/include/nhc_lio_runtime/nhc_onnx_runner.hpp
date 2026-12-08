// NHC-Net ONNX Runtime 推理封装（C++ 侧，阶段 5）
//
// 设计要点：
//   1. 输入严格为 (1, 1, 10, 9) 的 float32 张量：通道顺序 [ax, ay, az, wx, wy, wz, roll, pitch, yaw]；
//   2. 归一化统计量由 Python 训练时导出（stats.json），此处必须显式传入，**不使用任何内置默认值**；
//   3. 模型文件 SHA-256 必须与调用方提供的期望值一致，否则拒绝加载（防止误用旧模型）；
//   4. 推理输入含 NaN/Inf、维度不符、输出非有限值时，抛出异常（由节点捕获并输出中文错误），
//      **不允许静默返回 0 速度**。
//
// 注意：本文件尚未在 ROS 2 环境下编译验证（阻塞 B1），属「源码就绪、未编译」状态。

#pragma once

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

namespace nhc_lio
{

class NhcOnnxRunner
{
public:
  struct Config
  {
    std::string model_path;
    std::string expected_sha256;      // 空字符串表示跳过校验（不推荐）
    std::string input_name;
    std::string output_name;
    int window_size;                  // 10
    int channels;                     // 9
    std::vector<float> feature_mean;  // 长度 = channels
    std::vector<float> feature_std;   // 长度 = channels
    int intra_op_threads;             // 0 = 由 ORT 决定
  };

  explicit NhcOnnxRunner(const Config & config)
  : config_(config)
  {
    validate_config();
    if (!config_.expected_sha256.empty()) {
      const std::string actual = sha256_of_file(config_.model_path);
      if (actual != config_.expected_sha256) {
        throw std::runtime_error(
          "NHC 模型 SHA-256 校验失败：期望 " + config_.expected_sha256 + "，实际 " + actual);
      }
    }

    env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "nhc_lio_runtime");
    Ort::SessionOptions options;
    if (config_.intra_op_threads > 0) {
      options.SetIntraOpNumThreads(config_.intra_op_threads);
    }
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
    session_ = std::make_unique<Ort::Session>(*env_, config_.model_path.c_str(), options);

    Ort::AllocatorWithDefaultOptions allocator;
    input_name_ = session_->GetInputNameAllocated(0, allocator).get();
    output_name_ = session_->GetOutputNameAllocated(0, allocator).get();

    const auto input_shape = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    const auto output_shape = session_->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (input_shape.size() != 4 || input_shape[1] != 1 ||
      (input_shape[2] > 0 && input_shape[2] != config_.window_size) ||
      (input_shape[3] > 0 && input_shape[3] != config_.channels))
    {
      throw std::runtime_error("NHC 模型输入形状与配置不符，期望 (B,1,10,9)");
    }
    if (output_shape.empty() || (output_shape.size() >= 2 && output_shape[1] != 2)) {
      throw std::runtime_error("NHC 模型输出形状与配置不符，期望 (B,2)");
    }
  }

  // 输入：窗口 (window_size × channels) 的原始（未归一化）特征
  // 输出：{v_lat, v_up}，单位 m/s；推理耗时写入 inference_ms_
  std::pair<double, double> infer(const std::vector<float> & window, double * inference_ms)
  {
    const std::size_t expected = static_cast<std::size_t>(config_.window_size * config_.channels);
    if (window.size() != expected) {
      throw std::runtime_error("NHC 推理输入维度错误：期望 " + std::to_string(expected) + "，实际 " +
              std::to_string(window.size()));
    }

    std::vector<float> normalized(expected);
    for (std::size_t i = 0; i < expected; ++i) {
      if (!std::isfinite(window[i])) {
        throw std::runtime_error("NHC 推理输入包含 NaN/Inf，拒绝推理");
      }
      const std::size_t channel = i % static_cast<std::size_t>(config_.channels);
      normalized[i] = (window[i] - config_.feature_mean[channel]) / config_.feature_std[channel];
    }

    const std::array<int64_t, 4> shape{1, 1, config_.window_size, config_.channels};
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
      memory_info, normalized.data(), normalized.size(), shape.data(), shape.size());

    const std::array<const char *, 1> input_names{input_name_.c_str()};
    const std::array<const char *, 1> output_names{output_name_.c_str()};

    const auto start = std::chrono::steady_clock::now();
    auto outputs = session_->Run(
      Ort::RunOptions{nullptr}, input_names.data(), &input_tensor, 1, output_names.data(), 1);
    const auto end = std::chrono::steady_clock::now();
    if (inference_ms != nullptr) {
      *inference_ms = std::chrono::duration<double, std::milli>(end - start).count();
    }

    const float * data = outputs.front().GetTensorData<float>();
    const double v_lat = static_cast<double>(data[0]);
    const double v_up = static_cast<double>(data[1]);
    if (!std::isfinite(v_lat) || !std::isfinite(v_up)) {
      throw std::runtime_error("NHC 推理输出非有限值，拒绝使用该观测");
    }
    return {v_lat, v_up};
  }

private:
  void validate_config() const
  {
    if (config_.model_path.empty()) {
      throw std::runtime_error("NHC 模型路径为空");
    }
    if (config_.window_size != 10 || config_.channels != 9) {
      throw std::runtime_error("NHC 网络输入必须为 10×9（论文 Fig.2）");
    }
    if (config_.feature_mean.size() != static_cast<std::size_t>(config_.channels) ||
      config_.feature_std.size() != static_cast<std::size_t>(config_.channels))
    {
      throw std::runtime_error("归一化统计量维度必须等于通道数 9");
    }
    for (float s : config_.feature_std) {
      if (!(s > 0.0F)) {
        throw std::runtime_error("归一化标准差必须为正");
      }
    }
  }

  static std::string sha256_of_file(const std::string &)
  {
    // 真实实现需引入 SHA-256（如 OpenSSL 或自实现），此处保留接口以明确契约；
    // 若调用方要求校验却未提供实现，按失败处理（绝不静默放行）。
    throw std::runtime_error("SHA-256 校验尚未链接实现（编译时需链接 OpenSSL）");
  }

  Config config_;
  std::unique_ptr<Ort::Env> env_;
  std::unique_ptr<Ort::Session> session_;
  std::string input_name_;
  std::string output_name_;
};

}  // namespace nhc_lio
