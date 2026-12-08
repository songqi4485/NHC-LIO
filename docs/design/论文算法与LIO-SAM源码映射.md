# 论文算法与 LIO-SAM 源码映射

- 目的：把论文 II-A~II-D 的每个算法要素，映射到 `ros2_ws/src/lio_sam/`（SHA `237878d5…`）的具体文件与函数行号，并标明本工程的改造动作
- 行号基于固定快照实测（阶段 1 审查），升级上游 SHA 后必须重核

---

## 一、系统级映射

| 论文要素 | 论文位置 | LIO-SAM 对应实现 | 现状 | 本工程动作 |
| --- | --- | --- | --- | --- |
| 系统输入（3D LiDAR / IMU / 预训练网络） | Fig. 1、Fig. 3 | `imageProjection`（点云）+ `imuPreintegration`（IMU）+ `mapOptimization`（因子图） | 已有前两者 | 新增 `nhc_lio_runtime` 提供第三路输入 |
| LiDAR 前端（特征提取、scan-to-map） | II-C-3、式 (17)~(19) | `featureExtraction.cpp`（281 行）、`imageProjection.cpp::projectPointCloud`（L564~L625） | 完整 | 不改动 |
| 关键帧策略（1 m / 10°） | II-C-3 | `mapOptimization.cpp::saveFrame()`（L1357~L1382），参数 `surroundingkeyframeAddingDistThreshold` / `...AngleThreshold` | 默认 1.0 m / 0.2 rad（≈11.46°） | 通过参数注入改为 1.0 m / 0.1745 rad，登记差异 T-05 |
| LiDAR 里程计因子 | 式 (20) | `mapOptimization.cpp::addOdomFactor()`（L1384~L1398） | 完整 | 噪声参数化（现为硬编码） |
| IMU 预积分因子 | 式 (3)~(10)、II-C-1 | `imuPreintegration.cpp::IMUPreintegration`（L172~L541），`ImuFactor`（L405）、零偏 `BetweenFactor`（L408）、位姿先验（L412） | 完整（独立子图） | 不改动；仅补充零偏输出供 NHC 输入去偏置使用（可选） |
| NHC 伪观测（NHC-Net） | 式 (2)、II-B | **无** | 缺失 | 新增 `python/nhc_lio/models`（训练）+ `nhc_lio_runtime`（ONNX 推理） |
| NHC 因子（残差/雅可比） | 式 (13)~(15)、II-C-2 | **无** | 缺失 | 新增自定义因子（C++/Python 各一份） |
| NHC 自适应噪声 | 式 (16)、II-C-2 | **无** | 缺失 | 新增 `adaptive_noise` 模块 + 参数 |
| 三类因子联合优化 | 式 (21)、II-D | `mapOptimization::saveKeyFramesAndFactor()`（L1499~L1583） | 只有 odom/GPS/loop 三类 | 插入 `addNHCFactor()`（L1511 与 L1517 之间） |
| 回环 | Fig. 11 | `addLoopFactor()`（L1479~L1497）、`loopClosureThread` | 完整 | 不改动；实验开关 |

## 二、因子图内部结构映射

| 论文概念 | GTSAM 实体 | 代码位置 | 键（Symbol） |
| --- | --- | --- | --- |
| 车辆状态 $X_i=[R,p,v,b]$ | `Pose3` / `Vector3` / `ConstantBias` | `using symbol_shorthand::X/V/B`（`mapOptimization.cpp` L21~L24） | `X(i)`、`V(i)`、`B(i)` |
| 先验因子 | `PriorFactor<Pose3>` | L1389 | `X(0)` |
| LiDAR 里程计因子 | `BetweenFactor<Pose3>` | L1395 | `X(i-1)`-`X(i)` |
| GPS 因子 | `GPSFactor` | L1470 | `X(i)` |
| 回环因子 | `BetweenFactor<Pose3>` | L1490 | `X(from)`-`X(to)` |
| IMU 因子 | `ImuFactor` | `imuPreintegration.cpp` L405 | `X/V/B(k-1)`-`X/V/B(k)` |
| **NHC 因子（新增）** | 自定义 `NoiseModelFactor2<Pose3,Pose3>` | 待新增 | `X(i)`-`X(j)`，$i=j-1$ |

**关键观察**：现有图中 `Pose3` 与 `Vector3/Bias` 分属两个 ISAM2 实例（`mapOptimization` 与 `imuPreintegration`），
NHC 因子若只挂 `Pose3`，则它约束的是「关键帧位姿」，速度变量仍由 IMU 子图单独估计；
这与论文式 (21) 中「同一 $X$ 内三类因子联合」在数学结构上不完全等价（见集成设计 §2）。

## 三、时间与数据流映射

| 时刻/数据 | 产生者 | 消费者 | 时间语义 |
| --- | --- | --- | --- |
| LiDAR 帧时间 $t_k$ | `imageProjection`（`header.stamp`） | 全链路 | 帧起始时间；逐点时间为相对偏移 |
| 关键帧时间 $t_i$ | `saveKeyFramesAndFactor()` → `cloudKeyPoses6D.time`（L1555） | 因子图、评估 | 关键帧位姿时间 |
| IMU 区间 $[t_i,t_j]$ | `imuPreintegration::odometryHandler`（L286~L470） | `ImuFactor` | 预积分区间 |
| 高频位姿 | `imuPreintegration::imuHandler`（L492~L540） | `TransformFusion`（L86~L170） | IMU 频率 |
| **NHC 观测（新增）** | `nhc_lio_runtime` | `mapOptimization` | 以关键帧时间对齐，允许 $\pm$ 半帧误差，超时丢弃 |

## 四、参数映射（论文参数 → LIO-SAM 参数名）

| 论文参数 | LIO-SAM 参数 | 当前值 | 备注 |
| --- | --- | --- | --- |
| 关键帧平移 1 m | `surroundingkeyframeAddingDistThreshold` | 1.0 | 一致 |
| 关键帧旋转 10° | `surroundingkeyframeAddingAngleThreshold` | 0.2 rad | 需改为 0.174 533 |
| — | `mappingProcessInterval` | 0.15 s | 论文未提，工程选择 |
| — | `numberOfCores` | 4 | 随实验显式设置 |
| — | `loopClosureEnableFlag` | true | 实验开关 |

## 五、改造清单（与阶段 6 对应）

| 文件 | 动作 | 预估行数 | 可回滚 |
| --- | --- | --- | --- |
| `mapOptimization.cpp` | 新增 NHC 订阅/缓存、`addNHCFactor()`、调用 1 行 | +120~180 | 是（全部标 `// NHC-LIO`） |
| `include/lio_sam/nhc_factor.hpp`（新增） | 因子类（残差 + 解析雅可比 + 噪声构造） | +150~200 | 是 |
| `include/lio_sam/utility.hpp` | NHC 参数声明 + 严格模式校验 | +80~120 | 是 |
| `imuPreintegration.cpp` | （可选）发布零偏供去偏置 | +30 | 是 |
| `nhc_lio_runtime/*` | 滑窗、推理、发布 | +400~600 | 新增包，独立 |

**不改动**：`imageProjection.cpp`、`featureExtraction.cpp` 的算法主体；上游 `LICENSE`、版权头。
