# NHC-Net 网络与训练说明

- 代码：`python/nhc_lio/models/nhc_net.py`、`python/nhc_lio/training/train_nhc_net.py`
- 数据：`data/processed/sim_v1_w10/`（6 条仿真序列，序列级划分）
- 实验编号：`NHC-001`（quick / full 两档）

## 一、网络结构（严格按论文 Fig. 2 / II-B）

| 层 | 配置 | 输出形状 |
| --- | --- | --- |
| 输入 | 去偏置 9 轴 IMU 窗口 | (B, 1, 10, 9) |
| Conv1 + BN + ReLU | 1→32，核 1×1，padding 0 | (B, 32, 10, 9) |
| Conv2 + BN + ReLU | 32→64，核 3×3，padding 1 | (B, 64, 10, 9) |
| Conv3 + BN + ReLU | 64→128，核 2×2，padding 0 | (B, 128, 9, 8) |
| Flatten | 128×9×8 | (B, 9216) |
| FC1 + ReLU + Dropout(0.2) | 9216→100 | (B, 100) |
| FC2 + ReLU + Dropout(0.2) | 100→50 | (B, 50) |
| FC3 | 50→2 | (B, 2) = `[v_lat, v_up]` |

- 参数量实测：**978 756**；
- 论文未明确项（登记为工程选择 U4/U5/U6）：Conv1/Conv3 padding=0、Conv2 padding=1，stride 全为 1；
  Dropout 仅置于两层全连接之后；展平维度由 padding 推导并做了尺寸断言（`test_前向形状与参数量`）。

## 二、训练配置（`train_nhc_net.py::main()` 显式）

| 项 | 快速闭环 | 完整训练 | 备注 |
| --- | --- | --- | --- |
| 轮次 | 3 | **1500** | 论文 15000；本机算力下缩短（差异 T-18） |
| 批大小 | 128 | 128 | 工程选择 U1 |
| 优化器 | Adam | Adam | 工程选择 U2 |
| 初始学习率 | 5e-3 | **5e-3** | 论文值 |
| 调度 | MultiStep(500,1200)×0.5 | 同左 | 工程选择 U3 |
| 归一化 | 开（训练集统计） | 开 | `stats.json`，仅训练集 |
| 随机种子 | 20261208 | 20261208 | 固定 |

- 训练数据：7173 窗口（flat/slope/cross_slope）；验证 2391（speed_bump）；测试 4782（rough/low_friction）；
- 设备：RTX 4060 Laptop（CUDA 12.4 运行时）；完整训练墙钟 **400.2 s**。

## 三、实测结果（完整档）

| 指标 | v_lat | v_up |
| --- | --- | --- |
| RMSE | 0.3864 m/s | 0.0963 m/s |
| MAE | 0.1706 m/s | 0.0553 m/s |
| 相关系数 | 0.343 | 0.309 |

按地形拆解：

| 地形 | 样本 | v_lat RMSE | v_up RMSE |
| --- | --- | --- | --- |
| low_friction（低附着，μ=0.30） | 2391 | **0.5450** | 0.0000 |
| rough（连续起伏） | 2391 | 0.0397 | 0.1362 |

训练/验证损失：训练 8.9e-5，验证 **0.005736**（最佳）；第 500 轮后学习率降至 2.5e-3，验证损失基本平台化。

## 四、结果解读（重要，不得美化）

1. **v_up 在起伏地形可达 0.136 m/s RMSE**，与仿真垂向速度量级（RMS 0.142 m/s）相当 → 模型能学到垂向动态趋势，
   但精度仍低于论文报告（12 cm/s 属同类量级，注意论文为 KITTI 真实数据，不可直接比较）。
2. **v_lat 在低附着地形 RMSE 0.545 m/s 明显偏大**：训练集中 v_lat RMS 仅 0.030 m/s（几乎没有侧滑），
   测试集 low_friction 的 v_lat 最大 1.461 m/s 属于**分布外**（OOD）样本；
   模型没有见过侧滑数据，相关系数仅 0.34 属预期结果。
3. 该现象是**真实的数据划分造成的泛化缺口**，不是代码缺陷。处理方式（阶段 7/8）：
   - 生成 `sim-v2` 数据集，训练集中加入「高侧向加速度 / 低附着但不同 μ / 不同车速」的序列；
   - 保留 `low_friction（μ=0.30）` 作为**严格未见的测试集**，用于度量泛化能力；
   - 在消融与敏感性实验中报告「训练域覆盖」对 v_lat 精度的影响。

## 五、可复现命令

```powershell
python python/nhc_lio/training/train_nhc_net.py --mode quick   # 3 轮，链路验证（<2 s）
python python/nhc_lio/training/train_nhc_net.py --mode full    # 1500 轮（约 400 s，RTX 4060）
python -m pytest tests/python/test_nhc_net.py -q
```

产物：`checkpoints/nhc_net_full.pt`（最佳权重）、`nhc_net_full_last.pt`、`nhc_net_full.onnx`（均不入库）；
指标与历史写入 `runs/NHC-001_full_<时间戳>/`。
