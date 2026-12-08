# LIO-SAM 源码改造点分析（第一阶段 · 只读分析）

- 分析时间：2026-12-08（UTC+8）
- 分析对象：`ros2_ws/src/lio_sam/`（LIO-SAM `ros2` 分支 @ `237878d58de0e371b95cbcf2944d095a7bd1c70c` 源码快照）
- 分析方式：通读 `utility.hpp`、`params.yaml`、`run.launch.py`、`CMakeLists.txt`、`package.xml`、`Dockerfile`、`README.md`；
  逐段阅读 `mapOptimization.cpp`、`imuPreintegration.cpp`；核对 `imageProjection.cpp` 的 ring/time 逻辑
- **本阶段不修改任何上游代码**，本文仅为改造设计输入

---

## 一、代码规模与文件职责

| 文件 | 行数（实测） | 职责 |
| --- | --- | --- |
| `src/mapOptimization.cpp` | 1779 | 关键帧管理、scan-to-map 残差、GTSAM 因子图（ISAM2）、GPS/回环因子、位姿修正、可视化 |
| `src/imuPreintegration.cpp` | 563 | IMU 预积分、零偏估计、IMU 因子、高频位姿传播、LiDAR 位姿融合（`TransformFusion`） |
| `src/imageProjection.cpp` | 687 | 点云去畸变、距离图像投影、ring/time 解析、`CloudInfo` 发布 |
| `src/featureExtraction.cpp` | 281 | 角点/面点特征提取 |
| `include/lio_sam/utility.hpp` | 466 | `ParamServer`（54 个 ROS 2 参数）、`imuConverter`、QoS 配置、坐标工具 |
| `launch/run.launch.py` | 77 | 启动 4 个节点 + `robot_state_publisher` + RViz2，仅传 `params_file` |
| `config/params.yaml` | 93（54 个参数） | 参数默认值（KITTI 风格标定与噪声） |

---

## 二、节点拓扑与数据流（实测 topic 名）

```
                /points (PointCloud2)              /imu/data (Imu)
                        │                                 │
                        ▼                                 ▼
        ┌──────────────────────────────┐    ┌───────────────────────────────────┐
        │ lio_sam_imageProjection      │    │ lio_sam_imuPreintegration         │
        │  - deskew (IMU/odom)         │    │  (A) IMUPreintegration            │
        │  - ring / time 解析            │    │      imu → 预积分 → IMU 因子       │
        │  - 距离图像 / 分割             │    │      odom 修正 → 零偏优化          │
        └──────────┬───────────────────┘    │  (B) TransformFusion              │
                   │ cloud_info             │      高频位姿融合                  │
                   ▼                        └───────┬───────────────▲───────────┘
        ┌──────────────────────────────┐            │               │
        │ lio_sam_featureExtraction    │            │ odomTopic     │ "lio_sam/mapping/
        │  corner / surf 特征           │            │ +"_incremental"│  odometry"
        └──────────┬───────────────────┘            │  (IMU 频率)    │ (关键帧频率)
                   │ cloud_info(feature)            ▼               │
                   ▼                        ┌───────────────────────┴───────────┐
        ┌──────────────────────────────┐    │ lio_sam_mapOptimization           │
        │  (与右图同一节点)              │───▶│  - scan2MapOptimization           │
        └──────────────────────────────┘    │  - saveKeyFramesAndFactor (ISAM2) │
                                            │  - correctPoses / publishOdometry │
                                            └───────────────────────────────────┘
```

关键接口（实测）：

| 方向 | Topic | 类型 | 频率 |
| --- | --- | --- | --- |
| `mapOptimization` → `imuPreintegration` | `lio_sam/mapping/odometry_incremental` | `nav_msgs/Odometry` | 关键帧频率 |
| `imuPreintegration` → `mapOptimization`（经 `TransformFusion`） | `odomTopic`（默认 `lio_sam/odometry/imu`） | `nav_msgs/Odometry` | IMU 频率 |
| `imuPreintegration` → `imageProjection` | `odomTopic + "_incremental"` | `nav_msgs/Odometry` | IMU 频率 |
| `imuPreintegration` 内部融合输入 | `lio_sam/mapping/odometry` | `nav_msgs/Odometry` | 关键帧频率 |
| `mapOptimization` 输出 | `lio_sam/mapping/odometry`、`.../odometry_incremental`、`.../path`、`.../trajectory`、`.../map_global` | — | — |

> **对 NHC 的意义**：`TransformFusion` 已经把「LiDAR 位姿」与「IMU 高频位姿」在第 95~170 行的
> `imuOdometryHandler` 中对齐，`odom.twist.twist.linear`（第 533~535 行）即**体坐标系速度**，
> 可直接作为论文自适应噪声中的 $v_{od}$ 来源，无需额外估计器。

---

## 三、`mapOptimization.cpp` 结构剖析

### 3.1 类成员与后端对象

| 位置 | 内容 |
| --- | --- |
| L29–L46 | `PointXYZIRPYT`（x,y,z,intensity,roll,pitch,yaw,time）与 `PointTypePose` |
| L49 | `class mapOptimization : public ParamServer` |
| L55–L60 | `NonlinearFactorGraph gtSAMgraph`、`Values initialEstimate`、`Values optimizedEstimate`、`ISAM2 *isam`、`Values isamCurrentEstimate`、`Eigen::MatrixXd poseCovariance` |
| L83–L89 | 关键帧点云容器 `cornerCloudKeyFrames` / `surfCloudKeyFrames`、位姿容器 `cloudKeyPoses3D` / `cloudKeyPoses6D` 与 `copy_*` |
| L106 | `laserCloudMapContainer`（局部地图缓存，回环修正时 `clear()`） |
| L139–L144 | 回环队列：`loopIndexContainer`、`loopIndexQueue`、`loopPoseQueue`、`loopNoiseQueue`、`loopInfoVec` |
| L156–L159 | `ISAM2Params`：`relinearizeThreshold = 0.1`、`relinearizeSkip = 1`（**硬编码**） |
| L161–L177 | 8 个发布器 + 3 个订阅器（`cloud_info`、GPS odom、`lio_loop/loop_closure_detection`）+ `SaveMap` 服务 |

### 3.2 主处理链

`laserCloudInfoHandler()`（L298–L332）：

```
cloud_info 到达
  └─ if (now - lastProcessed >= mappingProcessInterval)     // L312 参数化节流
        updateInitialGuess()                                // L316
        extractSurroundingKeyFrames()                        // L318
        downsampleCurrentScan()                              // L320
        scan2MapOptimization()                               // L322（LM 迭代，最大 30 次）
        saveKeyFramesAndFactor()                             // L324  ← 因子图入口
        correctPoses()                                       // L326
        publishOdometry() / publishFrames()                  // L328–L330
```

- `main()`（L1755–L1779）：`NodeOptions.use_intra_process_comms(true)` + `SingleThreadedExecutor`，
  另起两个 `std::thread`：`loopClosureThread`、`visualizeGlobalMapThread`。
- 回调中持 `std::lock_guard<std::mutex> lock(mtx)`，**串行执行**；`saveKeyFramesAndFactor` 位于该临界区内。

### 3.3 四个因子函数（逐行）

| 函数 | 行号 | 行为 | 噪声模型 |
| --- | --- | --- | --- |
| `addOdomFactor()` | L1384–L1398 | 首个关键帧加 `PriorFactor<Pose3>(X(0))`；否则加 `BetweenFactor<Pose3>(size()-1, size(), poseFrom.between(poseTo))` | **硬编码**：先验 `(1e-2, 1e-2, π², 1e8, 1e8, 1e8)`；里程计 `(1e-6, 1e-6, 1e-6, 1e-4, 1e-4, 1e-4)` |
| `addGPSFactor()` | L1400–L1477 | 从 `gpsQueue` 取时间窗 ±0.2 s 内的 GPS，多重门限（初始化、`poseCovariance`、5 m 间隔、协方差阈值），加 `GPSFactor` | 协方差来自消息，下限 `max(noise, 1.0)` |
| `addLoopFactor()` | L1479–L1497 | 队列非空时批量加 `BetweenFactor<Pose3>`，并置 `aLoopIsClosed = true` | 来自 `loopNoiseQueue` |
| `saveKeyFramesAndFactor()` | L1499–L1583 | 见下节 | — |

### 3.4 `saveKeyFramesAndFactor()` 精确结构（NHC 注入位置）

```
L1501–L1502  if (saveFrame() == false) return;          // 关键帧判定：距离 1.0 m / 角度 0.2 rad（参数化）
L1505        addOdomFactor();                            // ① 里程计因子（含首帧先验）
L1508        addGPSFactor();                             // ② GPS 因子
L1511        addLoopFactor();                            // ③ 回环因子
L1517        isam->update(gtSAMgraph, initialEstimate);  // ④ 唯一一次图更新（携带初值）
L1518        isam->update();                             // ⑤ 无新因子的重线性化
L1520–L1527  if (aLoopIsClosed) 额外 5 次 update 迭代
L1529–L1530  gtSAMgraph.resize(0); initialEstimate.clear();
L1533–L1556  取 isam->calculateEstimate() 末位 → 写入 cloudKeyPoses3D / cloudKeyPoses6D
L1561        poseCovariance = isam->marginalCovariance(size()-1)
L1564–L1569  回写 transformTobeMapped
L1572–L1582  保存关键帧点云 + updatePath
```

**索引语义（关键）**：

- 新关键帧索引 `j = cloudKeyPoses3D->size()`（加入前），上一关键帧索引 `i = j - 1`。
- `initialEstimate` 已在 `addOdomFactor()`（L1396）中插入 `X(j)`，因此 NHC 因子无需再提供初值。
- `gtSAMgraph` 在 L1529 被清空，**所有因子必须在 L1517 之前加入**，否则会被丢弃。

---

## 四、NHC 因子的注入设计

### 4.1 插入位置（结论）

> 在 `saveKeyFramesAndFactor()` 内，**`addLoopFactor()`（L1511）之后、`isam->update()`（L1517）之前**，
> 新增 `addNHCFactor();` 一行调用。

理由：

1. `addOdomFactor()` 之后：NHC 因子需要 `X(i)`、`X(j)` 两个位姿结点存在，且 `initialEstimate` 已含 `X(j)`。
2. `isam->update()` 之前：所有因子必须在同一次 `update` 中提交，否则会被 L1529 的 `gtSAMgraph.resize(0)` 清空。
3. 放在 `addGPSFactor()` / `addLoopFactor()` 之后：GPS 与回环会改变 `poseCovariance` 与位姿初值，
   NHC 的自适应噪声需要**使用最新估计**；且 GPS/回环缺失时 NHC 仍应可用（顺序不影响可加性）。
4. 不改动 L1518–L1527 的迭代逻辑：NHC 是普通 `NonlinearFactor`，与回环因子共享同一次重线性化。

### 4.2 残差与雅可比（按论文修正后的正确形式）

论文残差（原式 (15) 存在印刷笔误：$p_j-p_i$ 误印为 $p_j-p_j$，$t_{ij}$ 误印为 $t_j$）：

$$
\mathbf{r}_{v} \;=\; \frac{1}{t_{ij}}\,\big[\mathbf{R}_i^{\top}(\mathbf{p}_j-\mathbf{p}_i)\big]_{lat,\,up} \;-\; \mathbf{v}_{lat,\,up}^{net}
$$

- 状态量：$\mathbf{T}_i=(\mathbf{R}_i,\mathbf{p}_i)$、$\mathbf{T}_j=(\mathbf{R}_j,\mathbf{p}_j)$（GTSAM `Pose3`，`X(i)`/`X(j)`）。
- 观测：`v_lat, v_up`（NHC-Net 输出，体坐标系横向/垂向速度，单位 m/s）。
- 投影矩阵：$\mathbf{S}=\begin{bmatrix}\mathbf{e}_2^\top\\ \mathbf{e}_3^\top\end{bmatrix}$（本工程约定体坐标系 x 前、y 左、z 上）。
- 雅可比：对 $\boldsymbol{\xi}_i,\boldsymbol{\xi}_j\in\mathfrak{se}(3)$ 分别求导（右扰动约定，与 GTSAM `Pose3::ChartAtOrigin` 一致），
  $\partial \mathbf{r}/\partial \mathbf{p}_i = -\frac{1}{t_{ij}}\mathbf{S}\mathbf{R}_i^\top$，
  $\partial \mathbf{r}/\partial \mathbf{p}_j = +\frac{1}{t_{ij}}\mathbf{S}\mathbf{R}_i^\top$，
  $\partial \mathbf{r}/\partial \boldsymbol{\theta}_i$ 由 $\mathbf{R}_i^\top(\mathbf{p}_j-\mathbf{p}_i)$ 对右扰动求导得到（含 $\lfloor\cdot\rfloor_\times$ 项）。

**强制验收**：解析雅可比必须通过有限差分数值雅可比单元测试，最大绝对误差 $<10^{-5}$
（`tests/python` 与 `tests/cpp` 双份校验；Python 侧可在实现 GTSAM 因子前先用 NumPy 原型验证公式）。

### 4.3 观测来源与线程模型（不改动上游算法的关键）

问题：`mapOptimization` 内**没有 IMU 原始序列**（`CloudInfo` 只带 `imu_available`、`imu_roll_init` 等标量），
而 NHC-Net 需要连续 $W=10$ 帧去偏置 9 轴 IMU。

方案（推荐）：新增独立节点 `nhc_lio_runtime`（ROS 2，C++ 或 Python 均可），职责：

1. 订阅 `/imu/data` 与 `lio_sam/mapping/odometry_incremental`，维护长度 ≥ $W$ 的滑动窗口与零偏估计；
2. 用 ONNX Runtime 推理 NHC-Net → $(v_{lat}, v_{up})$；
3. 发布自定义消息 `nhc_lio_interfaces/NhcObservation`（含 `header.stamp`、关键帧索引、`v_lat`、`v_up`、置信度/耗时）；
4. `mapOptimization` 新增轻量订阅与缓存（`std::deque<NhcObservation>`），在 `addNHCFactor()` 中按时间戳取最近观测。

优势：

- 推理完全异步、独立进程，**不阻塞 LiDAR 回调**（`mappingProcessInterval = 0.15 s` 的实时性预算不被侵占）；
- 上游 `mapOptimization` 的改动仅为「一个订阅 + 一个成员 + 一个函数 + 一行调用」，
  便于将来自研部分的 diff 审查与回滚；
- ONNX Runtime 依赖不进入 `lio_sam` 包，避免污染第三方依赖树。

超时与退化策略（必须在实现时参数化）：

| 情形 | 处理 |
| --- | --- |
| 无最新 NHC 观测（超过 `nhc_timeout`） | 跳过该关键帧的 NHC 因子，中文告警，并计数 |
| 观测置信度低于阈值 | 降权或跳过（参数化） |
| 车辆静止（$v_{od}\approx 0$ 且 $\lVert\Delta da\rVert\approx 0$） | 噪声取 $\sigma_{\min}$（禁止 0），信息矩阵保持正定 |
| 推理异常/模型缺失 | 启动即校验模型路径，缺失时节点中文报错退出，主流程退化为纯 LIO-SAM |

### 4.4 自适应噪声与防奇异

论文原始形式 $\sigma_{NHC,x}=v_{od}\cdot|\Delta da|\cdot S_Y$ 在静止/直行时趋于 0，
`ISAM2` 会因信息矩阵奇异而失败。本项目强制采用：

$$
\sigma_{NHC} = \mathrm{clip}\big(\sigma_{\min} + v_{od}\cdot|\Delta da|\cdot S_Y,\ \sigma_{\min},\ \sigma_{\max}\big)
$$

- $\sigma_{\min}$、$\sigma_{\max}$、$S_Y$ 全部来自 `main()` 显式配置，**不得**在因子内部硬编码；
- 噪声模型建议 `noiseModel::Diagonal::Sigmas`（与上游 `addOdomFactor` 的单位一致：旋转 rad、平移 m）；
  两维残差对应 `(σ_lat, σ_up)`，允许各向异性（横向通常比垂向更紧）；
- 可选 Huber/Cauchy 鲁棒核（`noiseModel::Robust::Create`），核参数同样参数化；
- 日志需打印 `v_od`、`Δda`、`σ` 的实时值（中文），便于论文图「自适应噪声动态演化」直接取数。

### 4.5 与 `correctPoses()` 的关系

`correctPoses()`（L1585–L1616）仅在 `aLoopIsClosed` 时用 ISAM2 结果覆盖全部历史位姿。
NHC 因子会改变优化结果，因此**回环后的位姿修正会自动包含 NHC 影响**，无需额外代码；
但需注意 `laserCloudMapContainer.clear()` 的缓存失效逻辑不受影响。

---

## 五、`imuPreintegration.cpp` 分析（数据交换与 NHC 关联）

| 位置 | 内容 |
| --- | --- |
| L23–L170 | `TransformFusion`：订阅 `lio_sam/mapping/odometry`（L64）与 `odomTopic+"_incremental"`（L68），把 LiDAR 位姿与 IMU 位姿对齐，发布 `odomTopic`（L73）与 `lio_sam/imu/path` |
| L172–L541 | `IMUPreintegration`：双击分器（`imuIntegratorImu_` 高频传播、`imuIntegratorOpt_` 优化），`ISAM2 optimizer` |
| L252–L262 | 先验与噪声（**硬编码**）：`priorPoseNoise σ=1e-2`、`priorVelNoise σ=1e4`、`priorBiasNoise σ=1e-3`、`correctionNoise (0.05,0.05,0.05,0.1,0.1,0.1)`、`correctionNoise2 σ=1`、`noiseModelBetweenBias = (imuAccBiasN, …, imuGyrBiasN)` |
| L265–L284 | `resetOptimization()` / `resetParams()` |
| L286–L470 | `odometryHandler`：初始化（L308–L350）→ 每 100 个关键帧重置图并继承边缘协方差（L354–L381）→ 积分为 IMU 因子（L385–L405）→ 加零偏 BetweenFactor（L408）→ 加 LiDAR 位姿 Prior（L412）→ 优化 → 用新零偏重新传播（L440–L470） |
| L472–L490 | `failureDetection`：速度 > 30 m/s 或零偏模 > 1.0 时重置（**硬编码阈值**） |
| L492–L540 | `imuHandler`：`imuConverter` 应用外参 → 入队 → 单步积分 → `predict` → 发布 IMU 频率里程计（含 `twist.linear` = 体坐标系速度） |

**与 `mapOptimization` 的数据交换**：

1. `mapOptimization` 发布**关键帧位姿**（`mapping/odometry_incremental`）；
2. `imuPreintegration` 以该位姿为观测，构建「IMU 因子 + 零偏因子 + 位姿先验」局部图，估计零偏与速度；
3. 用新零偏重新积分，向 `TransformFusion` 输出 IMU 频率位姿，后者融合出 `odomTopic` 供 `imageProjection` 去畸变与外部使用。

**对 NHC 的意义**：

- NHC-Net 的输入要求「去偏置」IMU。零偏在 `imuPreintegration` 内估计但**不对外发布**，
  因此 `nhc_lio_runtime` 若要拿到零偏，有两条路径：
  (a) 由 `imuPreintegration` 增加一个中文日志/话题发布零偏（需改上游，diff 略大）；
  (b) `nhc_lio_runtime` 自行维护一个轻量零偏估计（启动静态窗口 + 低通），或先用 0 零偏 + ONNX 输入归一化近似。
  **建议 (b)**：不改上游即可训练/推理闭环，且论文中「去偏置」可解释为「使用静态初始化零偏 + 运行时在线补偿」，
  在文档中明确标注为**工程近似**（不冒充论文实现细节）。

---

## 六、`utility.hpp` 与参数体系冲突（核心改造项）

### 6.1 现状：三套参数来源

| 来源 | 位置 | 数量 | 特点 |
| --- | --- | --- | --- |
| ① C++ 硬编码默认值 | `utility.hpp` L157–L309 的 `declare_parameter("x", default)` | 54 | 编译期写死，任何人启动节点即生效 |
| ② YAML 默认值 | `config/params.yaml` | 54 | 与 ① **部分不一致**（见 6.2） |
| ③ launch 传参 | `run.launch.py` L16–L20 | 1（`params_file`） | 仅指定 YAML 路径，默认指向包内 `config/params.yaml` |

此外还有一批**不在参数系统内**的硬编码量（见第七节），同样违反「所有实验参数在 `main()` 中显式设置」。

### 6.2 已发现的三套默认值冲突（实测）

| 参数 | `utility.hpp` 默认 | `params.yaml` 默认 | 后果 |
| --- | --- | --- | --- |
| `lidarMinRange` | `5.5` | `1.0` | 未加载 YAML 时近处点被全部裁掉 |
| `imuAccNoise` | `9e-4` | `3.9939570888238808e-03` | IMU 噪声相差 4.4 倍，直接改变预积分权重 |
| `imuGyrNoise` | `1.6e-4` | `1.5636343949698187e-03` | 相差 9.8 倍 |
| `imuAccBiasN` | `5e-4` | `6.4356659353532566e-05` | 相差 7.8 倍 |
| `imuGyrBiasN` | `7e-5` | `3.5640318696367613e-05` | 相差 2 倍 |
| `extrinsicRot` / `extrinsicRPY` | 单位阵 | KITTI 旋转矩阵 | 未加载 YAML 时外参失效 |
| `pointCloudTopic` | `points` | `/points` | 相对/绝对命名差异 |
| `gpsTopic` | `lio_sam/odometry/gps` | `odometry/gpsz` | 话题不匹配 |
| `odomTopic` | `lio_sam/odometry/imu` | `odometry/imu` | 相对命名，随命名空间变化 |

> 含义：**同一份代码在「有没有加载 YAML」两种情况下行为不同**，这本身就是科研可追溯性的隐患。
> 上游能跑通是因为 `run.launch.py` 总把 `params.yaml` 传进去，但「隐藏默认值」依然存在。

### 6.3 参数分组（54 个，供改造时逐项迁移）

| 组 | 数量 | 参数名 |
| --- | --- | --- |
| 话题 | 4 | `pointCloudTopic`、`imuTopic`、`odomTopic`、`gpsTopic` |
| 坐标系 | 4 | `lidarFrame`、`baselinkFrame`、`odometryFrame`、`mapFrame` |
| GPS 策略 | 4 | `useImuHeadingInitialization`、`useGpsElevation`、`gpsCovThreshold`、`poseCovThreshold` |
| 地图导出 | 2 | `savePCD`、`savePCDDirectory` |
| 激光雷达 | 6 | `sensor`、`N_SCAN`、`Horizon_SCAN`、`downsampleRate`、`lidarMinRange`、`lidarMaxRange` |
| IMU | 9 | `imuAccNoise`、`imuGyrNoise`、`imuAccBiasN`、`imuGyrBiasN`、`imuGravity`、`imuRPYWeight`、`extrinsicRot`、`extrinsicRPY`、`extrinsicTrans` |
| LOAM 特征 | 4 | `edgeThreshold`、`surfThreshold`、`edgeFeatureMinValidNum`、`surfFeatureMinValidNum` |
| 体素滤波 | 3 | `odometrySurfLeafSize`、`mappingCornerLeafSize`、`mappingSurfLeafSize` |
| 运动约束 | 2 | `z_tollerance`、`rotation_tollerance` |
| CPU/节流 | 2 | `numberOfCores`、`mappingProcessInterval` |
| 邻近关键帧 | 4 | `surroundingkeyframeAddingDistThreshold`、`surroundingkeyframeAddingAngleThreshold`、`surroundingKeyframeDensity`、`surroundingKeyframeSearchRadius` |
| 回环 | 7 | `loopClosureEnableFlag`、`loopClosureFrequency`、`surroundingKeyframeSize`、`historyKeyframeSearchRadius`、`historyKeyframeSearchTimeDiff`、`historyKeyframeSearchNum`、`historyKeyframeFitnessScore` |
| 全局可视化 | 3 | `globalMapVisualizationSearchRadius`、`globalMapVisualizationPoseDensity`、`globalMapVisualizationLeafSize` |

### 6.4 改造方案（分三步，逐步降低风险）

**步骤 A：参数必须显式（消除隐藏默认值）**

- 将 `declare_parameter("x", default)` 改为**无默认值声明**：
  `declare_parameter("x", rclcpp::ParameterType::PARAMETER_DOUBLE)`（或 `PARAMETER_NOT_SET` 语义），
  若 YAML 未提供则启动即抛异常并中文报错；
- 或保留默认值但增加启动自检：`if (!has_parameter_override("x")) { 中文 ERROR + 退出 }`；
- 无论哪种方式，`main()` 之外不得存在「未被显式设置也能运行」的路径。

**步骤 B：单一参数源（`main()` → YAML → launch）**

```
scripts/run_experiment.py  (main() 中构造 ExperimentConfig)
        │  ① 序列化为 params_resolved.yaml（运行时唯一参数源）
        │  ② 快照 runs/run_YYYYMMDD_HHMMSS/params_snapshot.json（仅记录，不参与运行）
        ▼
ros2 launch nhc_lio_runtime experiment.launch.py params_file:=<生成的 yaml>
        │  ③ launch 只做「节点启动 + 参数传递」，声明 params_file 为必填（不再内置默认值）
        ▼
ParamServer（严格模式，缺参即失败）
```

**步骤 C：可追溯性**

- 启动时打印中文「参数生效表」（54 + NHC 参数全量，含来源标注 `[main]`）；
- 运行结束用 `ros2 param dump` 导出实际生效值到 `runs/<ts>/params_effective.yaml`，与 `params_snapshot.json` 对比，
  不一致即中文报错（防止 launch/YAML 层被偷偷覆盖）；
- JSON 仅作记录，**不作为运行参数来源**（符合任务书要求）。

### 6.5 兼容上游的落地方式

- 不重写 `ParamServer` 类，而是在其构造函数后追加 `strictMode` 校验逻辑（约 40 行）；
- 保留下游所有成员变量名与类型，避免大范围 diff；
- 新增参数（NHC 相关）以 `nhc_` 前缀追加声明，同样纳入严格模式；
- 全部改动集中在一个补丁内，并在文件头加 `// Modified by NHC-LIO reproduction project (2026)` 注释。

---

## 七、硬编码魔法数清单（改造时必须参数化）

| # | 位置 | 内容 | 建议归属 |
| --- | --- | --- | --- |
| 1 | `mapOptimization.cpp` L1388 | 首帧先验方差 `(1e-2,1e-2,π²,1e8,1e8,1e8)` | `optimization.prior_*` |
| 2 | L1392 | 里程计因子方差 `(1e-6,1e-6,1e-6,1e-4,1e-4,1e-4)` | `optimization.odom_*` |
| 3 | L156–L159 | ISAM2 `relinearizeThreshold=0.1`、`relinearizeSkip=1` | `optimization.isam2_*` |
| 4 | L1410、L1462 | GPS 门限：首帧位移 5 m、相邻 GPS 间隔 5 m | `gps.min_travel_*` |
| 5 | L1423、L1428 | GPS 时间窗 ±0.2 s | `gps.time_window` |
| 6 | L1468 | GPS 方差下限 `max(noise, 1.0)` | `gps.min_variance` |
| 7 | L1520–L1527 | 回环后固定 5 次额外 `update` | `optimization.loop_extra_updates` |
| 8 | `imuPreintegration.cpp` L252–L262 | 全部先验/修正噪声 | `imu_preint.*` |
| 9 | L354 | 每 100 个关键帧重置局部图 | `imu_preint.reset_interval` |
| 10 | L392、L460、L505 | 首帧 `dt = 1/500` 假定量测频率 | `imu_preint.nominal_rate` |
| 11 | L475、L483 | 失效检测阈值（速度 30 m/s、零偏 1.0） | `imu_preint.fail_*` |
| 12 | L217 | `const double delta_t = 0;` 死参数 | 删除或参数化 |
| 13 | `utility.hpp` L311 | `usleep(100)`（构造函数内阻塞，Windows 不兼容） | 移除 |
| 14 | `mapOptimization.cpp` L184–L189 | `std::getenv("HOME")` + `system("rm -r ...")` | 改用 `std::filesystem` + `savePCDDirectory` 参数校验 |
| 15 | `imageProjection.cpp` L582–L588 | Velodyne 无 ring 时的 `(verticalAngle + 63)/2` 均匀假设 | 由数据适配层保证提供 ring（见 KITTI 文档） |
| 16 | 全局 | 所有 `RCLCPP_*` 日志为英文 | 自研节点中文；上游日志保留原文并加中文摘要（见 8.3） |

---

## 八、改造边界、可移植性与日志策略

### 8.1 本阶段的「不改动」清单

- 不修改 `imageProjection` / `featureExtraction` / `imuPreintegration` / `mapOptimization` 的任何算法与参数默认值；
- 不删除、不重命名上游文件；
- 不引入 GPL 代码；
- 不改动 `config/params.yaml`（将在第二阶段以「生成物」方式取代，而不是编辑上游文件）。

### 8.2 可移植性事项（Windows / WSL 双端）

| 事项 | 现状 | 处理 |
| --- | --- | --- |
| 换行符 | 上游为 LF；`.gitattributes` 已强制 `eol=lf` | ✅ 已处理 |
| 路径 | 代码中使用 `/` 与 `std::getenv("HOME")` | WSL 内 `HOME` 正常；Windows 原生不支持（本就不选） |
| `usleep` | `utility.hpp` L311 | WSL/Linux 可用；如未来考虑 Windows 原生需替换为 `std::this_thread::sleep_for` |
| `system("rm -r")` | `mapOptimization` 保存地图时 | 安全风险（路径拼接注入），建议第二阶段替换 |
| 中文路径 | 工作区位于 `D:\APP\Graduate\CY`，WSL 内为 `/mnt/d/APP/Graduate/CY`（含中文？无，路径为 ASCII） | ✅ 无需转义；但 `results/figures/论文图复现` 等中文目录需在脚本中统一用 `pathlib.Path` 处理 |

### 8.3 中文日志策略（与约束 3 的边界）

- **自研代码**（`nhc_lio_*`、`python/nhc_lio`、`scripts/*`）：100% 中文输出。
- **上游第三方代码**：保留英文原文（修改即破坏「零改动快照」原则与可追溯性），
  但由 `nhc_lio_runtime` 在启动时打印中文「节点职责与关键参数摘要」，运行期由自研 Wrapper 输出中文状态行；
  文档中明确记录该取舍，避免被误解为「未遵守中文规范」。
- 所有**图表**（无论由 Python 还是 ROS 工具产出）一律中文，字体回退链与 `axes.unicode_minus=False` 由统一绘图模块强制执行。

---

## 九、风险与缓解

| # | 风险 | 等级 | 缓解 |
| --- | --- | --- | --- |
| R1 | NHC 因子解析雅可比推导错误，导致优化发散 | 高 | 强制有限差分校验（<1e-5）；先用数值雅可比跑通再替换；单元测试进 CI |
| R2 | 自适应噪声在静止时奇异 | 高 | `clip(σ_min, σ_max)` + 启动断言 + 静止场景专项测试（零速度序列） |
| R3 | NHC 观测与关键帧时间不同步 | 中 | 以 `header.stamp` 最近邻匹配 + 超时丢弃 + 统计跳过率 |
| R4 | 参数严格模式导致上游启动失败（漏配参数） | 中 | 生成 YAML 时以上游 54 参数为默认基线，逐项显式赋值并做「缺参演练」 |
| R5 | 修改 `mapOptimization` 后与上游升级冲突 | 中 | diff 最小化（≤ 6 处改动），全部加 `// NHC-LIO` 标记，升级时按标记重放 |
| R6 | ONNX Runtime 版本与 PyTorch 导出算子不兼容 | 中 | 固定 opset（建议 17）、冻结导出脚本、在 CI 中做「导出→加载→数值一致性」测试 |
| R7 | WSL 内 9p 文件系统编译慢 | 低 | 构建目录 mirror 到 ext4；实测后决定 |
| R8 | 回环 + NHC 同时触发导致 ISAM2 迭代不收敛 | 低 | 限制 NHC 因子仅在相邻关键帧、鲁棒核兜底、监控残差 |

---

## 十、改造清单（预估 diff）

| 文件 | 改动 | 预估行数 |
| --- | --- | --- |
| `ros2_ws/src/lio_sam/src/mapOptimization.cpp` | 新增成员（NHC 观测缓存、NHC 参数）、新增 `addNHCFactor()`、`saveKeyFramesAndFactor()` 加 1 行调用、新增订阅 | +120 ~ +180 |
| `ros2_ws/src/lio_sam/include/lio_sam/utility.hpp` | 追加 NHC 参数声明 + 严格模式校验 + 中文参数表打印 | +80 ~ +120 |
| `ros2_ws/src/lio_sam/include/lio_sam/nhc_factor.hpp`（新增） | NHC 因子类（残差 + 解析雅可比 + 噪声构造） | +150 ~ +200 |
| `ros2_ws/src/nhc_lio_interfaces/` | `NhcObservation.msg` 等接口 | +20 |
| `ros2_ws/src/nhc_lio_runtime/` | IMU 滑窗、ONNX 推理、发布观测、中文日志 | +400 ~ +600 |
| `scripts/run_experiment.py` | 参数中心 `main()`、YAML 生成、快照与校验 | +300 |

> 总计约 1000~1400 行新增，其中**对上游的侵入仅约 200 行**，其余为新增包与脚本。

---

## 十一、结论

1. NHC 因子的注入点唯一且清晰：`saveKeyFramesAndFactor()` 内、`addLoopFactor()` 与 `isam->update()` 之间（L1511 与 L1517 之间）。
2. 关键帧索引 `(i, j) = (size()-1, size())` 与 `initialEstimate` 的插入时机天然匹配，无需额外初值管理。
3. 参数体系存在**三套默认值 + 9 处实测冲突**，必须在动算法之前先完成「严格模式 + 单一来源」重构，否则实验不可追溯。
4. NHC 观测应由独立节点异步产生，`mapOptimization` 只承担「订阅 + 缓存 + 建因子」，把上游侵入控制在 200 行以内。
5. 上游存在 16 处硬编码魔法数与 3 处可移植性隐患，需在第二阶段按清单逐项参数化（不与 NHC 改造混在同一提交）。
