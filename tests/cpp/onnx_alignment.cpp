// C++ ↔ Python ONNX 数值对齐工具（阶段 5 验收项）
//
// 用法：
//   ./onnx_alignment <model.onnx> <alignment_inputs.txt> <cpp_out.txt>
//
// 约定：
//   1. 输入文件每行 90 个浮点数（已归一化的 10×9 窗口），逐行推理；
//   2. 输出文件每行 2 个浮点数 [v_lat, v_up]；
//   3. 任何维度/NaN/加载错误都以中文报错并返回非零退出码（不静默）���
//
// 说明：**本文件尚未在 ROS 2/ONNX Runtime 环境下编译验证**（阻塞 B1）；
//       首次编译如遇 ONNX Runtime 头文件/库路径差异，请按 docs/environment/ROS2环境安装手册.md §6 调整。

#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

namespace
{
constexpr int kWindow = 10;
constexpr int kChannels = 9;
constexpr int kFeatures = kWindow * kChannels;  // 90

std::vector<std::vector<float>> 读取输入(const std::string & path)
{
  std::ifstream fh(path);
  if (!fh) {
    throw std::runtime_error("无法打开输入文件：" + path);
  }
  std::vector<std::vector<float>> 样本;
  std::string 行;
  std::size_t 行号 = 0;
  while (std::getline(fh, 行)) {
    if (行.empty()) {
      continue;
    }
    ++行号;
    std::istringstream ss(行);
    std::vector<float> 数值;
    float 值 = 0.0F;
    while (ss >> 值) {
      数值.push_back(值);
    }
    if (static_cast<int>(数值.size()) != kFeatures) {
      throw std::runtime_error(
        "第 " + std::to_string(行号) + " 行特征数应为 " + std::to_string(kFeatures) +
        "，实际 " + std::to_string(数值.size()));
    }
    样本.push_back(std::move(数值));
  }
  if (样本.empty()) {
    throw std::runtime_error("输入文件没有任何样本：" + path);
  }
  return 样本;
}
}  // namespace

int main(int argc, char ** argv)
{
  if (argc != 4) {
    std::cerr << "用法：" << argv[0] << " <model.onnx> <alignment_inputs.txt> <cpp_out.txt>\n";
    return 2;
  }
  const std::string 模型路径 = argv[1];
  const std::string 输入路径 = argv[2];
  const std::string 输出路径 = argv[3];

  try {
    const auto 样本 = 读取输入(输入路径);

    Ort::Env 环境(ORT_LOGGING_LEVEL_WARNING, "nhc_alignment");
    Ort::SessionOptions 选项;
    选项.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
    Ort::Session 会话(环境, 模型路径.c_str(), 选项);

    Ort::AllocatorWithDefaultOptions 分配器;
    const std::string 输入名 = 会话.GetInputNameAllocated(0, 分配器).get();
    const std::string 输出名 = 会话.GetOutputNameAllocated(0, 分配器).get();

    const auto 输入形状 = 会话.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (输入形状.size() != 4 || 输入形状[2] != kWindow || 输入形状[3] != kChannels) {
      std::cerr << "错误：模型输入形状与 10×9 不符\n";
      return 3;
    }
    const auto 输出形状 = 会话.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (输出形状.size() < 2 || 输出形状[1] != 2) {
      std::cerr << "错误：模型输出形状与 (B,2) 不符\n";
      return 3;
    }

    std::ofstream 输出(输出路径);
    if (!输出) {
      throw std::runtime_error("无法写入输出文件：" + 输出路径);
    }

    Ort::MemoryInfo 内存 = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const std::array<int64_t, 4> 形状{1, 1, kWindow, kChannels};
    const std::array<const char *, 1> 输入名数组{输入名.c_str()};
    const std::array<const char *, 1> 输出名数组{输出名.c_str()};

    for (const auto & 窗口 : 样本) {
      std::vector<float> 缓冲(窗口.begin(), 窗口.end());
      for (float v : 缓冲) {
        if (!std::isfinite(v)) {
          throw std::runtime_error("输入包含 NaN/Inf，拒绝推理");
        }
      }
      Ort::Value 张量 = Ort::Value::CreateTensor<float>(
        内存, 缓冲.data(), 缓冲.size(), 形状.data(), 形状.size());

      auto 结果 = 会话.Run(
        Ort::RunOptions{nullptr}, 输入名数组.data(), &张量, 1, 输出名数组.data(), 1);
      const float * 数据 = 结果.front().GetTensorData<float>();
      if (!std::isfinite(数据[0]) || !std::isfinite(数据[1])) {
        throw std::runtime_error("模型输出非有限值");
      }
      输出 << 数据[0] << ' ' << 数据[1] << '\n';
    }

    std::cout << "对齐推理完成：样本数 " << 样本.size() << "，输出写入 " << 输出路径 << '\n';
    return 0;
  } catch (const std::exception & e) {
    std::cerr << "对齐工具执行失败：" << e.what() << '\n';
    return 1;
  }
}
