# NHC 因子图集成设计

- 目的：在「论文式 (21) 单图联合优化」与「LIO-SAM 双图结构」之间做出可论证、可测试、可回滚的工程选择
- 前置结论：论文把先验、IMU、NHC、LiDAR 四类残差写在同一个 $X$ 的最小化式 (21) 中；
  而 LIO-SAM 实际是两个 ISAM2 实例（Pose3 图 + IMU 图），通过位姿修正量单向传递耦合

---

## 一、四个候选方案

| 方案 | 描述 | 数学一致性 | 改动量 | 可测试性 | 结论 |
| --- | --- | --- | --- | --- | --- |
| A | 仅在 `mapOptimization` 的 Pose3 图加 NHC 因子 | 中：约束了关键帧位姿，但速度不被 NHC 直接观测 | 小（≈200 行） | 高：可用轨迹/高程漂移直接评估 | ✅ 快速版（NHC-LIO-I/II/III 主实现） |
| B | 在 `imuPreintegration` 的 Pose3/V/B 图加 NHC 因子 | 高：可同时约束速度与姿态，接近论文 | 中：需把 NHC 观测送入 IMU 子图并处理 100 帧重置 | 中：子图被反复重置，因子需重建 | ⚠️ 作为「论文对齐版」可选实现 |
| C | 仅建立显式关键帧↔时间戳映射，仍用 A | 中 | 极小 | 高 | ✅ 与 A 合并实施（映射是 A 的必备基础） |
| D | 设计统一关键帧状态图（合并两图） | 最高 | 大（需重写上游架构，违背「最小侵入」） | 低（风险高） | ❌ 本工程不采用，仅作为后续研究建议 |

**选型**：**C + A 作为主实现**（`NHC-LIO-I/II/III` 全部基于此），
**B 作为可选对齐模式**（参数 `nhc_graph_mode: pose_only | pose_velocity`），
并在论文对照实验中显式标注两种模式的差异；D 写入《后续研究建议》。

## 二、为什么 A 不等于论文式 (21)（必须写进差异表）

1. 式 (21) 的 $X$ 含 $v$，NHC 残差对 $v$ 的约束会通过 IMU 因子传播到姿态；
   方案 A 中 NHC 只作用于 $R,p$，速度仍由 IMU 子图独立估计，**耦合方向单向**（位姿修正 → 预积分初值），
   而非双向联合。
2. 方案 A 的 NHC 因子约束「$i\to j$ 的平均速度」，与论文的「关键帧间匀速假设」一致，
   因此在**位姿层**数学等价；差异只在「速度变量是否参与优化」。
3. 论文未给出其代码实现，无法确认其是否为单图；因此本工程按「可验证、可回滚」原则实现 A(主) + B(备)，
   并在所有涉及 NHC-LIO-III 的结论中注明模式。

## 三、状态键与时间映射（方案 A 落地）

```
关键帧索引 j = cloudKeyPoses3D->size()（加入前）
上一关键帧 i = j - 1
X(j) 的初值由 addOdomFactor() 插入（mapOptimization.cpp L1396）
NHC 因子：X(i) --- X(j)，τ = t_j - t_i = cloudKeyPoses6D.back().time 与当前时间差
观测：NhcObservation{header.stamp ≈ t_j, v_lat, v_up, sigma_lat, sigma_up, confidence}
```

| 数据 | 来源 | 校验规则 |
| --- | --- | --- |
| 关键帧时间 $t_i$ | `cloudKeyPoses6D->points[i].time` | 必须单调递增，$\tau>0$（否则跳过并计数） |
| NHC 观测时间 | `NhcObservation.header.stamp` | 与 $t_j$ 偏差 ≤ `nhc_time_align_tol`（默认半帧），否则丢弃 |
| NHC 观测索引 | `NhcObservation.keyframe_index` | 若与 $j$ 不符，优先按时间戳匹配，冲突则丢弃并告警 |
| 零偏（用于去偏置） | `imuPreintegration`（可选发布）或静态估计 | 缺失时使用静态估计并在日志标注 |

**禁止**：按消息到达顺序绑定因子；必须按时间戳 + 索引双重校验。

## 四、数据流设计

```
/imu/data ──► nhc_lio_runtime
                 ├─ 去偏置（零偏来源见上）
                 ├─ 滑动窗口 W=10（不足则 window_valid=false）
                 ├─ ONNX Runtime 推理（目标 <6 ms，论文值）
                 └─ 发布 /nhc/observation
                              │
lio_sam/mapping/odometry_incremental ──►（用于 v_od 与时间对齐参考）
                              ▼
mapOptimization
   laserCloudInfoHandler → saveKeyFramesAndFactor
       addOdomFactor
       addNHCFactor        ← 读取缓存中最新的 NhcObservation（按时间戳匹配）
       addGPSFactor
       addLoopFactor
       isam->update
```

- 线程：`mapOptimization` 为单线程执行器 + 内部 OpenMP；NHC 推理在独立进程/节点，不阻塞 LiDAR 回调；
- 缓存：`std::deque<NhcObservation>`，保留最近 `nhc_cache_size`（默认 200）条，按时间检索；
- 发布频率：每个关键帧一次（与论文「关键帧频率」一致），不按 IMU 频率建因子。

## 五、失败与降级策略

| 情形 | 处理 | 日志（中文） |
| --- | --- | --- |
| 无观测（超时） | 跳过该关键帧 NHC 因子 | 「跳过 NHC 因子：未收到有效观测（已超时 X 毫秒）」 |
| `window_valid=false` | 跳过 | 「跳过 NHC 因子：IMU 窗口不足」 |
| 置信度 < 阈值 | 降权或跳过（参数化） | 「NHC 观测置信度偏低，已降权」 |
| σ 越界 | clip 到 [σ_min, σ_max] | 「NHC 噪声已截断」 |
| 推理失败/模型缺失 | 节点启动即失败退出；主链路退化为纯 LIO | 「NHC 模型加载失败：<原因>」 |
| 观测与关键帧时间错配 | 丢弃 | 「NHC 观测与关键帧时间不匹配，已丢弃」 |
| 优化不收敛（残差爆炸） | 该次迭代丢弃 NHC 因子并重试一次 | 「NHC 因子导致不收敛，已回退本次约束」 |

## 六、方案定义（实验口径）

| 方案 | 观测 | 噪声 | 说明 |
| --- | --- | --- | --- |
| LIO-SAM（基线） | 无 NHC | — | 上游原版（仅参数化） |
| NHC-LIO-I | $v_{lat}=v_{up}=0$ | 固定保守值 | 传统 NHC |
| NHC-LIO-II | NHC-Net 预测 | 固定（取 III 的中位数） | 消融用 |
| NHC-LIO-III | NHC-Net 预测 | 自适应式 (16) + clip | 论文主方法 |
| Oracle-NHC | 仿真真值速度 | 自适应 | 上限分析，**明确标注非论文方法** |

## 七、测试矩阵（阶段 6 验收）

| 测试 | 方法 | 通过标准 |
| --- | --- | --- |
| 残差正确性 | 5 类几何构型（直行/左转/右转/上坡/横坡）手算对比 | < 1e-12 |
| 解析雅可比 | 中心差分，200 组随机位姿 × 7 工况 | 最大绝对误差 < 1e-5 |
| 噪声正定 | 静止/直行/低速/高速/极端 S_Y | σ∈[σ_min,σ_max]，σ²>0 有限 |
| 时间对齐 | 构造错位观测 | 必须丢弃并计数 |
| 退化回归 | `nhc_enable=false` | 轨迹与基线逐位一致（bitwise 或 <1e-9） |
| 收敛性 | 开启 NHC 后残差单调下降 | 无非有限值、无迭代发散 |

## 八、可回滚设计

- 所有上游改动集中在 3 个文件、≤ 200 行，且以 `// NHC-LIO BEGIN/END` 标注，可整块删除；
- NHC 因子类独立成头文件，删除后上游可原样编译；
- 参数开关 `nhc_enable`（默认 false）保证默认可退化为基线。
