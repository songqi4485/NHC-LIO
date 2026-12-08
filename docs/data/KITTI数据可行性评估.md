# KITTI 数据可行性评估

- 编制时间：2026-12-08（UTC+8）
- 状态：**仅做数据结构与适配方案研究，未下载任何 KITTI 数据**（任务书明确禁止本阶段下载完整数据集）
- 目的：判断「KITTI → LIO-SAM 输入 / NHC-Net 标签」的可行性，明确**原始数据**与**工程估算数据**的边界

---

## 一、结论先行

| 结论 | 说明 |
| --- | --- |
| ✅ 点云可用 | `velodyne/*.bin` 为 Velodyne HDL-64E 的 `N×4 float32`，可直接解析为 `x,y,z,intensity` |
| ⚠️ ring 需自行生成 | `.bin` **不含** `ring` 字段，需按垂直角反解（方案见 §3） |
| ⚠️ 逐点时间需自行估算 | `.bin` **不含**逐点时间戳，需按方位角线性插值（方案见 §4） |
| ⚠️ IMU 必须来自 raw 数据集 | **odometry benchmark 不含 IMU**；LIO-SAM 是强耦合 LIO，必须有 IMU → 训练与 LIO 运行应使用 `raw`（`*_sync`）数据 |
| ✅ NHC 标签可直接取 | OXTS 的 `vl`（左向）、`vu`（垂向）速度即论文所需体坐标系横向/垂向速度标签 |
| ⚠️ 标签含噪声 | OXTS 速度有零漂与量化误差，需滤波与静止段校正；属**原始测量**而非真值 |
| ✅ 坐标系与 LIO-SAM 一致 | Velodyne/OXTS 均为 x 前、y 左、z 上，可直接作为 `baselinkFrame` 语义 |

---

## 二、两套 KITTI 数据的差异（选型前提）

| 维度 | odometry benchmark（`dataset/sequences/`） | raw data（`2011_09_26/2011_09_26_drive_XXXX_sync/`） |
| --- | --- | --- |
| 点云 | `velodyne/000000.bin`（10 Hz） | `velodyne_points/data/*.bin`（10 Hz） |
| IMU / GPS | ❌ **无** | ✅ `oxts/`（100 Hz，含 30 维 IMU/GPS 组合量测） |
| 参考位姿 | ✅ `poses/00.txt`（cam0→world，逐帧 3×4） | ⚠️ 无真值位姿，只能由 OXTS 的 lat/lon/alt/roll/pitch/yaw 反算（Mercator→ENU，含漂移） |
| 标定 | `calib.txt`（P0~P3、Tr） | `calib_imu_to_velo.txt`、`calib_velo_to_cam.txt`、`calib_cam_to_cam.txt` |
| 时长 | 长（序列 00 有 4541 帧 ≈ 454 s） | 短（单 drive 约 100~500 帧，1~5 分钟） |
| 序列划分 | 00–10 有真值、11–21 无真值 | 多个日期 × 多个 drive |

**关键判断**：LIO-SAM 依赖 IMU 预积分与 9 轴姿态初始化，**没有 IMU 的 odometry 序列无法直接运行**。
因此：

- **训练 NHC-Net**：必须用 `raw`（`*_sync`）的 OXTS（100 Hz）→ 标签 `vl/vu` 与 10×9 输入，
  位姿真值由 OXTS 反算（标注为「估算参考」）。
- **LIO 精度评估**：优先用 `odometry 00–10` 的 `poses/*.txt` 作为真值，但需为其**补充 IMU**——
  这在学术上不可接受（会引入伪数据），因此评估将改为：
  (a) 用 raw 序列 + OXTS 位姿作弱监督参考（明确标注漂移风险）；
  (b) 或用仿真数据做主要精度评估，KITTI 仅作**定性/相对比较**（基线 vs +NHC）。
- 该取舍需在第二阶段开始前由用户确认（见 §12 Q2）。

---

## 三、点云格式与 ring 生成

### 3.1 原始格式（实测于公开文档与上游 `kitti2bag.py`）

- 文件：`velodyne/000000.bin`（odometry）或 `velodyne_points/data/0000000000.bin`（raw）
- 内容：`float32` 小端，逐点 4 个分量 `(x, y, z, reflectance)`，`reflectance ∈ [0,1]`
- 规模：约 1.0~1.3×10⁵ 点/帧；每帧约 1.9 MB（`N×16` 字节，估算）
- 坐标系：x 前、y 左、z 上（Velodyne 本体），单位 m
- 传感器：Velodyne HDL-64E，垂直 FOV 约 +2° ~ −24.8°，水平 360°，10 Hz

### 3.2 ring 生成方案对比

| 方案 | 做法 | 优点 | 缺点 | 结论 |
| --- | --- | --- | --- | --- |
| A. 线性俯仰分箱（上游 `kitti2bag.py` 做法） | `pitch = asin(z/‖p‖)`，在 `[−24.8°, +2.0°]` 上线性映射到 64 档：`idx = floor((pitch + 24.8°)/26.8° × 64)`，截断到 `[0,63]` | 实现 5 行 | HDL-64E 上下两组激光间隔不同（上 32 束约 1/3°、下 32 束约 1/2°），线性假设在中段产生错档 | ⚠️ 仅作兜底 |
| B. 标定俯仰表最近邻（推荐） | 依 HDL-64E 标定（或对全序列俯仰角做 KMeans/直方图峰值提取），得到 64 个参考俯仰角，取最近邻 | 分档准确、ring 单调 | 需一次性标定或统计 | ✅ **主方案** |
| C. LIO-SAM 自身回退 | `imageProjection.cpp` L582–L588：无 `ring` 时用 `(verticalAngle + 63)/2` 的均匀假设 | 零成本 | 与 A 同源误差，且要求 `N_SCAN=64` 均匀 2° 间隔 | ❌ 不采用 |

**验证方法**：统计每 ring 的点数分布（应近似均匀，且与相邻帧一致）；同一 ring 的点应形成连续的水平扫描线；
与 `pitch` 直方图峰值比对（64 个峰应清晰可辨）。

### 3.3 生成 `PointCloud2` 的字段要求（LIO-SAM 实测约束）

`imageProjection.cpp` 的行为（已核对源码）：

| 检查点 | 行号 | 行为 |
| --- | --- | --- |
| 字段探测 | L286–L307 | 依次查找字段名 `"ring"`；若无且 `sensor == velodyne`，则 `ringFlag = 2` 走俯仰角回退；否则 ERROR 退出 |
| 时间字段 | L310–L323 | 查找 `"time"` 或 `"t"`；缺失则 `deskewFlag = -1` → **去畸变被禁用**并告警「system will drift significantly」 |
| 时间语义 | L271–L272 | `timeScanCur = 首点时间戳`，`timeScanEnd = timeScanCur + points.back().time` → `time` 必须是**相对帧首的秒偏移**，且按扫描顺序递增 |
| 投影 | L580–L622 | `rowIdn = ring`（`ringFlag==1`），列号由方位角量化 |

因此适配层必须输出字段：`x, y, z`（float32）、`intensity`（float32）、`ring`（uint16）、`time`（float32）。

QoS 参考（`utility.hpp` L447–L464）：`qos_lidar` = KEEP_LAST 5、BEST_EFFORT、VOLATILE。

---

## 四、逐点相对时间的估算

### 4.1 公式

KITTI 不提供逐点时间，只能假设「匀速旋转 + 方位角与时间线性相关」：

$$
t_k \;=\; t_0 \;+\; \alpha\,\frac{\big(\theta_k-\theta_{ref}\big)\bmod 2\pi}{2\pi}\;T_{scan},
\qquad T_{scan}=0.1\ \mathrm{s}
$$

- $\theta_k=\operatorname{atan2}(y_k,x_k)$（雷达本体水平角），$\theta_{ref}$ 为帧首方位角（取第一点或按扫描方向重新定标）；
- $\alpha=\pm1$ 表示旋转方向（HDL-64E 顺时针，需在实现中标定一次并固定）；
- 归一化后 `time ∈ [0, T_scan)`，与 LIO-SAM 的 `points.back().time ≈ T_scan` 语义一致。

### 4.2 误差来源与本项目的处理

| 误差源 | 影响 | 处理 |
| --- | --- | --- |
| 非匀速旋转（电机抖动） | 时间线性假设失效（毫秒级） | 无法从数据恢复，**在文档中明确标注为工程近似** |
| 帧首方位角定标不准 | 整体时间偏移（恒定） | 用第一点方位角，并在相邻帧做一致性检查 |
| 方位角跨越 ±π 的环绕 | 时间跳变 | 展开（unwrap）后再计算 |
| 一帧含多次重叠扫描 | 同一方位角出现多次 | 以「角度单调递增段」切分，或按点数/64 分配 |

### 4.3 验证方法（不依赖真值）

1. **自洽性**：`time` 随点序单调不减（允许极小抖动），`max(time) ≈ 0.1`。
2. **物理一致性**：相邻两帧同一方位角的点，其空间位移应与 `v·T_scan` 同量级。
3. **与 IMU 一致性**：用 OXTS 的 `wz`（航向角速度）积分，预测 0.1 s 内的转角，与「点云配准得到的帧间转角」比较（误差应 < 数度）。
4. **闭环验证**：去畸变前后，静止/低速路段的地面点厚度应明显减小（可作为定性指标）。

---

## 五、OXTS（raw data）字段与频率

`oxts/data/0000000000.txt` 每行 **30 个**逗号分隔数值（KITTI 官方 devkit 定义）：

| 索引 | 名称 | 含义 | 单位 |
| --- | --- | --- | --- |
| 0–2 | `lat, lon, alt` | 纬度、经度、海拔 | °, °, m |
| 3–5 | `roll, pitch, yaw` | 姿态（IMU 体坐标系） | rad |
| 6–8 | `vn, ve, vf` | 北向、东向、前向速度 | m/s |
| 9–11 | `vl, vu, ax` | 左向、垂向速度；x 加速度 | m/s, m/s, m/s² |
| 12–14 | `ay, az, af` | y/z/前向加速度 | m/s² |
| 15–17 | `al, au, wx` | 左向、垂向加速度；绕 x 角速度 | m/s², rad/s |
| 18–20 | `wy, wz, wf` | 绕 y/z/前向角速度 | rad/s |
| 21–23 | `wl, wu, pos_accuracy` | 绕 y/垂向角速度；定位精度 | rad/s, m |
| 24–26 | `vel_accuracy, navstat, numsats` | 速度精度、导航状态、卫星数 | m/s, —, — |
| 27–29 | `posmode, velmode, orimm` | 定位/测速/定向模式 | — |

- 频率：**100 Hz**（`oxts/timestamps.txt`，UTC 纳秒精度，格式 `YYYY-MM-DD HH:MM:SS.nnnnnnnnn`）
- 与点云对齐：`velodyne_points/timestamps.txt` 为 10 Hz，逐帧取最近 OXTS 时刻或线性插值
- 上游 `kitti2bag.py` 使用 `af/al/au` 作为线加速度、`wf/wl/wu` 作为角速度（见其 L94–L99），与本表一致

---

## 六、坐标系与标定链

| 坐标系 | 轴定义 | 标定文件 |
| --- | --- | --- |
| Velodyne | x 前、y 左、z 上 | `calib_velo_to_cam.txt` 的 `R`、`T`（velo→cam0） |
| IMU/OXTS | x 前、y 左、z 上 | `calib_imu_to_velo.txt` 的 `R`、`T`（imu→velo） |
| Camera 0 | x 右、y 下、z 前 | `calib_cam_to_cam.txt` |
| odometry `calib.txt` | `Tr` = velo→cam0；`P0` = 相机内参投影矩阵 | `Tr` |

变换链（用于真值对齐）：

```
T_world_cam0   ← poses/00.txt（3×4，行主序）
T_cam0_velo    ← calib.txt 的 Tr（或 calib_velo_to_cam 的 R|T 取逆）
T_world_velo   = T_world_cam0 · T_cam0_velo
T_velo_imu     ← calib_imu_to_velo 取逆
```

映射到 LIO-SAM：

- `extrinsicRot` / `extrinsicRPY`：应配置为 **IMU→LiDAR 的旋转**（上游 `params.yaml` 给出 KITTI 经验值，
  但须用 `calib_imu_to_velo.txt` 的实测值替换，并记录到运行快照）；
- `extrinsicTrans`：`calib_imu_to_velo.txt` 的平移部分；
- `sensor: velodyne`、`N_SCAN: 64`、`Horizon_SCAN` 建议 1800（Velodyne 水平分辨率），
  上游 YAML 注释亦标注 Velodyne 用 1800。

---

## 七、速度标签：OXTS → NHC-Net 监督

### 7.1 直接可取（原始测量）

$$
v_{lat} = v_{l}\ (\text{OXTS index } 9), \qquad v_{up} = v_{u}\ (\text{OXTS index } 10)
$$

- 二者已是**体坐标系**分量（x 前、y 左、z 上），与 NHC-Net 输出 `(v_lat, v_up)` 语义完全一致；
- 单位 m/s，100 Hz，与 IMU 同源同时刻，**无时间对齐问题**。

### 7.2 必须做的处理

| 处理 | 原因 | 方法 |
| --- | --- | --- |
| 零速修正 | OXTS 在静止时 `vl/vu` 有零漂（±0.05 m/s 量级） | 用 `vf` 与 `wz` 判断静止（阈值参数化），把静止段标签置 0 |
| 低通滤波 | 速度含高频噪声，与 10 帧窗口（0.1 s）不匹配 | 与窗口同宽（0.1 s）的滑动平均或 Butterworth（截止频率在 `main()` 显式） |
| 异常剔除 | GPS 失锁时速度可能突跳 | 用 `pos_accuracy`、`vel_accuracy`、`numsats` 做质量门限 |
| 标签屏蔽 | 打滑/急转时 NHC 假设不成立 | 依 `|Δda|` 与 `|v|` 生成 mask（参数化），训练时忽略 |

### 7.3 备选（工程估算，标注清楚）

用位姿差分求体坐标系速度：$v = \frac{1}{\Delta t}R_i^\top(p_j-p_i)$，投影到 y/z。
该方法**与 NHC 残差同构**，若直接用作标签会造成「标签=模型输入推导结果」的循环论证，
**仅用于自检与论文对比图的辅助曲线，不用于训练**。

---

## 八、10×9 输入的构造流程

```
OXTS 100 Hz 原始行
   │ ① 解析 30 维 → 取 wx,wy,wz（17,18,19）、ax,ay,az（11,12,13）、roll,pitch,yaw（3,4,5）
   │ ② 去偏置：陀螺/加计零偏（工程估算：静止段均值；或 imuPreintegration 输出，标注来源）
   │ ③ 时间对齐：以关键帧/点云帧时刻为中心，取前后共 10 帧（0.1 s 窗口）
   ▼
(B, 1, 10, 9) 张量  →  NHC-Net  →  (v_lat, v_up)
   ▲                                   │
   └──────── 标签：同窗口的 vl/vu 均值 ──┘（MSE 损失）
```

注意事项：

- **9 通道顺序必须与论文一致**：`wx, wy, wz, ax, ay, az, roll, pitch, yaw`（形状 `(B,1,10,9)`）；
- **去偏置**：KITTI 不提供零偏真值，本项目采用「静止段估计 + 在线补偿」的工程方案，需在文档与图表中**明确标注**；
- **窗口跨越序列边界**：必须在序列内构造，禁止跨序列拼接（数据泄漏）；
- **训练/验证/测试划分**：按**完整 drive / sequence** 划分（例如 raw 的 drive 编号），
  划分清单写入 `data/processed/splits.json`，并由 `main()` 显式指定。

---

## 九、原始数据 vs 工程估算数据（必须区分）

| 数据项 | 来源 | 性质 | 是否可用于「复现论文数值」 |
| --- | --- | --- | --- |
| 点云 `x,y,z,reflectance` | `.bin` 原始 | **原始** | ✅ |
| `ring` | 由俯仰角反解 | **工程估算** | ⚠️ 影响特征提取质量，需验证 |
| 逐点 `time` | 由方位角插值 | **工程估算** | ⚠️ 影响去畸变，需验证 |
| IMU 加速度/角速度 | OXTS `af/al/au`、`wf/wl/wu` | **原始（100 Hz）** | ✅ |
| roll/pitch/yaw | OXTS | **原始** | ✅ |
| 零偏 | 静止段估计 / 预积分输出 | **工程估算** | ⚠️ 标注 |
| `v_lat, v_up` 标签 | OXTS `vl/vu` | **原始测量（含噪声）** | ✅（论文亦用同类量） |
| 参考位姿（raw） | OXTS → Mercator → ENU | **工程估算（含漂移）** | ⚠️ 仅作弱参考 |
| 参考位姿（odometry 00–10） | `poses/*.txt` | **官方真值** | ✅ 但缺 IMU |
| 传感器外参 | `calib_*.txt` | **原始标定** | ✅（不得修改原文件） |

> 纪律：任何「工程估算」项在图表标题、表格注释与文档中必须带「估算」字样，禁止表述为论文原始数据。

---

## 十、数据规模与磁盘预估（估算，未实测）

| 数据集 | 内容 | 估算大小 | 备注 |
| --- | --- | --- | --- |
| odometry 00–10（有真值） | velodyne only，约 23201 帧 | 约 40~45 GB | 单帧约 1.9 MB |
| odometry 11–21（无真值） | velodyne only | 约 35~40 GB | 仅测试用 |
| raw 单 drive（`*_sync`） | 4 相机 + velodyne + oxts | 约 3~5 GB | 仅取 velodyne+oxts 可降至约 0.5~1 GB |
| 处理后（`data/processed`） | 去偏置 IMU、滑窗索引、标签 | 约 1~3 GB | 视序列数 |

D 盘当前剩余 222.1 GB，**空间充足**；但本阶段**不下载**，下载清单与顺序需用户确认（见 §12）。

---

## 十一、风险与缓解

| # | 风险 | 等级 | 缓解 |
| --- | --- | --- | --- |
| K1 | odometry 序列无 IMU，无法直接跑 LIO-SAM | **高** | 改用 raw 数据；或主要精度评估放在仿真数据，KITTI 仅做相对比较（需用户确认） |
| K2 | ring 反解错档导致特征退化 | 中 | 标定表 + 分布验证；必要时只用方案 B 并对 64 束做可视化抽检 |
| K3 | 时间估算误差导致去畸变变差 | 中 | 三项自洽性验证；对比「去畸变开/关」的漂移差异 |
| K4 | 标签零漂污染训练 | 中 | 静止检测 + 低通 + mask；训练集/验证集分别统计标签分布 |
| K5 | raw 位姿漂移污染评估 | 中 | 用回环段/闭合段做一致性检查；结论表述为「相对改善」而非绝对精度 |
| K6 | 下载体积大、耗时长 | 低 | 先下 1~2 个 drive 验证管线，再决定规模 |

---

## 十二、待用户确认

| 编号 | 问题 | 建议 |
| --- | --- | --- |
| Q1 | 训练数据是否采用 **KITTI raw（`*_sync`，含 100 Hz OXTS）**？ | ✅ 建议采用（唯一含 IMU 的选项） |
| Q2 | 精度评估是否接受「仿真数据为主 + KITTI 相对比较」？ | ✅ 建议接受（避免为 odometry 序列伪造 IMU） |
| Q3 | 首批下载范围（建议 2~3 个 drive，约 3~10 GB）？ | 先小规模验证管线 |
| Q4 | 是否允许在 `data/raw/kitti/` 下保存原始 `.bin`（已被 `.gitignore` 排除）？ | ✅ 建议允许（不入库） |

---

## 十三、本阶段明确未做的事

- 未下载任何 KITTI 文件（无 `.bin`、无 `oxts`、无 `poses`）；
- 未修改任何原始标定文件；
- 未实现 KITTI 适配器代码（仅设计）；
- 未生成任何「看起来像实验结果」的数据或图表。
