# ONNX 部署与一致性验证

- 代码：`python/nhc_lio/models/onnx_export.py`、`ros2_ws/src/nhc_lio_runtime/include/nhc_lio_runtime/nhc_onnx_runner.hpp`
- 模型：`checkpoints/nhc_net_full.onnx`（3.8 MB，opset 17，批维可动态）
- 状态：**Python 侧已实测通过**；C++ 侧「源码就绪，未编译」（阻塞 B1，无 ROS 2/ONNX Runtime 环境）

## 一、导出契约

| 项 | 值 |
| --- | --- |
| 输入名 | `imu_window` |
| 输入形状 | `(B, 1, 10, 9)`，float32；通道顺序 `[ax, ay, az, wx, wy, wz, roll, pitch, yaw]` |
| 输出名 | `v_lat_vup` |
| 输出形状 | `(B, 2)`，单位 m/s |
| 归一化 | 训练集 `stats.json` 的均值/标准差，**必须随模型一起分发** |
| 文件校验 | SHA-256（记录在 `评价指标.json` 的 `ONNX.SHA256`） |

导出脚本内部依次执行：`torch.onnx.export` → `onnx.checker.check_model` → ONNX Runtime 复算比对。

## 二、实测一致性

| 检查 | 结果 |
| --- | --- |
| ONNX checker | ✅ 通过 |
| PyTorch vs ONNX Runtime（64 个测试样本） | 最大绝对误差 **3.638e-12** |
| 单位置一致性（快速档 3 轮模型） | 3.725e-08 |
| 模型文件大小 | 3 823.2 KB |

## 三、推理延迟（CPU，单样本，ONNX Runtime 1.30.0）

| 指标 | 完整档模型 | 快速档模型 |
| --- | --- | --- |
| 中位数 | **0.224 ms** | 0.099 ms |
| P95 | 0.309 ms | 0.149 ms |

- 预热 10 次、重复 200 次取中位数与 P95；
- 论文报告单次推理约 6 ms（KITTI，C++ 环境），本工程 CPU 上 0.2 ms 属**量级更小**，
  原因是：网络相同但输入仅为 10×9 且 ORT 图优化开启；**不得据此宣称快于论文**（环境与硬件不同）。

## 四、C++ 推理模块契约（`NhcOnnxRunner`）

| 约束 | 实现 |
| --- | --- |
| 输入维度 | 必须为 `10×9`，否则抛异常（不静默补零） |
| NaN/Inf | 检查输入与输出，非有限即抛异常 |
| 归一化 | 由调用方显式传入 `feature_mean`/`feature_std`（9 维），无内置默认值 |
| 模型版本 | `expected_sha256` 与文件实际 SHA-256 不一致即拒绝加载 |
| 线程 | `intra_op_threads` 显式配置 |
| 失败处理 | 抛出 `std::runtime_error`，由节点捕获并输出中文错误；**绝不返回伪造的零速度** |

> 已知限制：`sha256_of_file` 当前为接口占位（抛异常），编译时需链接 OpenSSL 或改用其他实现；
> 在实现完成前，如传入非空 `expected_sha256` 会显式失败（宁失败不静默）。

## 五、未完成项（如实记录）

| 项 | 原因 | 计划 |
| --- | --- | --- |
| C++ 编译与运行验证 | 无 ROS 2 / ONNX Runtime（B1） | 环境就绪后 `colcon build` + `NHC_ENABLE_ONNX_INFERENCE=ON` |
| Python 与 C++ 数值对齐 | 同上 | 用同一 ONNX 与同一组输入做逐元素比对（目标 <1e-6） |
| TensorRT/GPU Provider | 任务未要求 | 可选优化 |
| ONNX 动态批次在 C++ 侧使用 | C++ 走 batch=1 | 保持 batch=1（实时场景无需批量） |
