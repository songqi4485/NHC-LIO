# 中文变更记录（CHANGELOG_CN）

## [阶段 2] 2026-12-08 — 论文数学模型与源码映射

- 论文：`docs/paper/NHC-LIO_...pdf` 全文提取（11 页，21 个公式定位）→ `docs/paper/论文全文提取.txt`
- 新增：`docs/paper/论文公式逐项推导.md`、`docs/paper/论文未明确参数与工程选择.md`
- 新增：`docs/design/论文算法与LIO-SAM源码映射.md`、`docs/design/NHC因子图集成设计.md`、`docs/design/论文复现差异追踪表.md`
- 新增：自动化管理文件 5 份（状态、任务板、决策、变更、阻塞）
- 新增：`docs/development/第一阶段成果复核.md`
- 提交：`分析：完成论文公式与源码架构映射`

## [阶段 1 补充] 2026-12-08 — 工程骨架

- 新增 `python/nhc_lio` 六个包 + `visualization/style.py`（中文字体回退链）
- 新增 `nhc_lio_interfaces`（`NhcObservation.msg`）与 `nhc_lio_runtime`（节点骨架 + launch）
- 参数「只声明不设默认值」，launch 的 `params_file` 必填无默认值
- 新增 `tests/python/test_skeleton.py`（6 用例），全量 15 passed / 1 skipped
- 提交：`构建: 补齐 Python 与 C++ 工程骨架并通过冒烟测试`

## [阶段 1] 2026-12-08 — 工程初始化与环境审计

- 环境只读审计（Windows/WSL2/Docker/ROS 2/Python/字体）→ 2 份环境文档
- 固定 LIO-SAM 快照 + SHA-256 清单 + 上游来源记录
- 选型报告、系统架构、改造点分析、KITTI 可行性、第一阶段实施记录
- `scripts/check_env.py` 只读自检 + `tests/python/test_environment.py`
- 提交：`构建：初始化NHC-LIO复现工程与基础框架`

## [阶段 3 第一增量] 2026-12-08 — 仿真物理内核

- 新增 `python/nhc_lio/geometry/se3.py`（SE(3)/SO(3)、相对位姿、体坐标系速度）
- 新增 `python/nhc_lio/simulation/{terrain,vehicle}.py`（8 类地形 + 动态自行车/Pacejka/悬架/侧倾 + IMU 比力合成）
- 新增 `tests/python/test_simulation_physics.py`（9 项物理一致性测试）
- 修复轮胎侧向力符号（Fy=-μFz·sin(C·atan(Bα))），消除转弯发散；修复后轴地形梯度误用前轴的问题
- gtsam 在 Windows/py3.12 无轮子 → 阶段 6 采用自研 SE(3) GN 复刻（D-003 生效）
- 提交：`仿真: 实现高保真车辆动力学与多地形高程场内核`

## [阶段 3] 2026-12-08 — 高保真多地形仿真平台

- 新增 `simulation/sensors.py`：IMU（200 Hz，白噪声/零偏随机游走/饱和）+ 64 线 LiDAR（光线步进 + 二分，ring 与逐点相对时间）
- 新增 `simulation/scenarios.py`：8 类地形目录、三条路线、纯跟踪 + 曲率限速控制器、场景配置
- 新增 `simulation/runner.py`：物理循环、真值与标签（绝对高程、体坐标 v_lat/v_up）、npz/meta/CSV 落盘
- 新增 `scripts/run_simulation.py`：`main()` 中显式配置全部仿真参数，中文进度与统计表
- 新增 `tests/python/test_simulation_sensors.py`（5 项）：LiDAR 字段合法性、IMU 采样率与噪声、运行器一致性
- 修复 4 个物理缺陷：轮胎侧向力符号、后轴梯度误用、垂向基准（绝对高程）、悬架阻尼误用绝对地形变化率
- 完成 6 地形 × 12 s 采集（14400 IMU 样本 / 360 帧点云），低附着 v_lat 最大 1.46 m/s，减速带 v_up 最大 0.48 m/s
- 文档：`docs/simulation/` 4 份（选型/车辆地形/传感器/采集记录）
- 提交：`仿真：完成高保真多地形车辆仿真平台`

## [阶段 4] 2026-12-08 — 数据接口、标签生成与质量检查

- 新增 `data/adapters.py`：DatasetAdapter 协议、SimulationAdapter（实测）、Kitti/Rosbag 占位、校准与真值提供者
- 新增 `data/windowing.py`：10×9 滑窗（通道顺序 [ax..az,wx..wz,roll,pitch,yaw]）与 [v_lat,v_up] 标签、训练集归一化
- 新增 `data/quality.py`：时间戳/频率/NaN/标签范围/坐标系一致性/点云字段/划分泄漏检查
- 新增 `data/dataset.py` 与 `scripts/build_dataset.py`：序列级划分 → 滑窗 → 落盘（train 7173 / val 2391 / test 4782）
- 修复：IMU 采样网格抖动（166.7 Hz → 200.0 Hz）；JSON 元数据统一 LF
- 文档 4 份：统一数据接口设计、仿真数据采集报告、标签生成与坐标系验证、数据质量检查报告
- 提交：`数据：完成仿真数据采集与标签生成`

## [阶段 5] 2026-12-08 — NHC-Net 训练与 ONNX 部署

- 新增 `models/nhc_net.py`：论文 Fig.2 结构（Conv 32/64/128，核 1×1/3×3/2×2，FC 100/50，Dropout 0.2），978,756 参数
- 新增 `models/onnx_export.py`：导出（opset 17、批维动态）、onnx.checker、ORT 一致性、延迟统计、SHA-256
- 新增 `training/train_nhc_net.py`：main() 显式配置，quick（3 轮）/ full（1500 轮）两档，MSE + Adam + MultiStep
- 新增 C++ 推理封装 `nhc_onnx_runner.hpp`（维度/NaN/SHA 校验、失败即异常，未编译 B1）+ CMake 选项 NHC_ENABLE_ONNX_INFERENCE
- 完整训练 400 s（RTX 4060）：验证损失 0.005736；测试 v_lat RMSE 0.386 / v_up RMSE 0.096 m/s
- ONNX 一致性：PyTorch vs ORT 最大绝对误差 3.6e-12；CPU 推理 0.224 ms（P95 0.309 ms）
- 如实记录泛化缺口：训练集无侧滑样本，低附着测试集 v_lat RMSE 0.545（OOD），计划在阶段 7 用 sim-v2 数据补充训练覆盖
- 新增 `tests/python/test_nhc_net.py`（7 项）；全量 43 passed / 1 skipped
- 文档 2 份：NHC-Net 网络与训练说明、ONNX 部署与一致性验证
- 提交：`模型：完成NHC-Net训练与ONNX部署`

## [阶段 6] 2026-12-08 — NHC 因子与自适应噪声

- 新增 `factors/nhc_factor.py`：2 维残差 + 解析雅可比（右扰动 [θ,ρ] 约定），含中心差分数值雅可比对照
- 新增 `factors/adaptive_noise.py`：σ = clip(σ_min + v_od·|Δd_a|·S_Y, σ_min, σ_max)，三种方案与 Oracle 噪声定义
- 新增 `optimization/pose_graph.py`：SE(3) 位姿图 Gauss-Newton（稀疏正规方程，D-003 复刻），里程计 + NHC + 先验
- 新增 `geometry/se3.retract`：统一 [θ,ρ] 局部坐标到 se3_exp 的 [ρ,θ] 换序（修复雅可比列错位缺陷）
- 新增 `lio_sam/include/lio_sam/nhc_factor.hpp`（新增文件，未修改上游；GTSAM 因子 + 内部差分雅可比）
- 新增 `docs/algorithm/` 2 份：NHC 因子与自适应噪声、集成补丁说明（补丁未应用，待 B1）
- 测试 17 项全部通过：7 类几何 + 60 组随机雅可比误差 <1e-8；噪声上下界；求解器收敛/抑漂/退化
- 全量测试 60 passed / 1 skipped；上游快照校验仍通过
- 提交：`算法：完成NHC因子与自适应噪声实现`

## [阶段 7 首轮] 2026-12-08 — 端到端链路打通（部分通过）

- 新增 `pipeline/lidar_odometry.py`（点到点 ICP + 体素降采样）、`pipeline/e2e.py`（关键帧 + 位姿图 + 四方案）
- 新增 `evaluation/metrics.py`（ATE/RPE/高程漂移/单位距离漂移，固定首帧对齐）
- 新增 `models/onnx_infer.py`（ONNX 推理封装，契约与 C++ 一致）
- 新增 `scripts/run_experiment.py`：单入口跑 5 方案 × N 序列，产出指标/轨迹/参数快照
- 仿真新增竖直障碍物（电线杆 + 围墙），修复「纯地面场景 LiDAR 不可观测」；点云 z 范围由 0.12 m 扩展至 4.1 m
- 首轮结果不稳定：NHC 未显优势、低附着序列发散；已定位根因（τ=0.2 s 与瞬时标签不匹配；GN 无阻尼/线搜索）并写入修复计划
- 提交：`实验: 打通端到端链路并完成首轮对比（结果不稳定，阶段七部分通过）`

## [阶段 7 第二轮] 2026-12-08 — 修复 τ/求解器并定位根因（仍部分通过）

- 关键帧间隔修正：点云抽样 2→1（10 Hz，τ=0.1 s，位移≈1.2 m）
- Oracle 观测改为真值区间平均速度（与残差定义一致）
- 求解器升级为 Levenberg–Marquardt（阻尼自适应 + 步长接受/重试）
- 新增姿态观测边（模拟 IMU 定向），默认关闭以免引入「真值姿态」强假设
- 复测结论：NHC 仍不优于基线（ATE 3.9 → 4.3~7.9 m），Oracle 同样不优
- 根因定位：航向随机游走（0.01 rad/帧，累积 0.11 rad）使前向速度被投影出 1.3 m/s 视在侧滑，
  NHC 反向纠正拖偏轨迹；真实 LIO 的姿态来自 IMU（≈0.1°），本工程缺该环节（B1 直接后果）
- 下一轮：陀螺积分姿态初值 + 姿态边（非真值）、重构噪声模型后复测

## [阶段 7 第三轮] 2026-12-08 — 姿态先验尝试（未成功，登记 B5）

- 里程计噪声调整为平移 0.06 m / 旋转 0.002 rad（贴近 LiDAR 里程计比例）
- 新增 `_gyro_attitudes`：陀螺积分姿态（初值取首帧真值，对应 IMU 初始化），作为绝对姿态边
- 结果：无姿态边时 NHC 在 rough 略优（2.61 vs 3.90）、low_friction 明显变差（4.23 vs 1.05）；oracle 亦不优
- 加姿态边（真值+噪声 / 陀螺）后全部方案退化到 40 m 量级 → 姿态边实现或权重存在缺陷
- 已登记阻塞 B5 并给出 4 步定位思路；当前稳定配置为「姿态边关闭」
- 诚实结论：阶段 7 仍部分通过，NHC 未显示优势，不得作为正面结论

## [阶段 7 第四轮] 2026-12-08 — 姿态边坐标系修正（关键修复）

- 根因：真值姿态在世界系，而位姿图以首帧单位阵初始化（rough 首帧航向 29.73°），
  导致 σ=0.02 的姿态边与 σ=1e-6 的先验冲突，整条轨迹被拖偏（40 m 级退化）
- 修复：所有基于真值的观测（姿态、oracle 速度）先变换到图初始化帧 T0^{-1}T_k
- 对照：无姿态边 2.306 m → 正确坐标系姿态边 1.079 m（ATE 降 53%）；世界系姿态边无效
- 修正后完整对比：rough 高程 0.040（nhc_i）vs 0.363 m（基线）；low_friction 传统 NHC 1.87 m、
  固定噪声 1.78 m、NHC-Net+自适应 0.62 m、oracle 0.45 m、基线 0.47 m
- 定性规律与论文一致：传统 NHC 在有侧滑时有害 → NHC-Net 缓解 → 完美观测最优
- 新增 tests/python/test_pose_graph_attitude.py（2 项回归：可解且不拖位置、世界系注入必冲突）
- 全量测试 62 passed / 1 skipped

## [阶段 7 第五轮] 2026-12-08 — 消融与敏感性矩阵完成

- 新增 `scripts/run_ablation.py`：11 条目 × 2 序列（约束轴 3 + 固定噪声 4 + 自适应尺度 2 + 基线/Oracle）
- 新增 `PipelineConfig.nhc_axes` 支持仅横向 / 仅垂向消融（另一轴噪声置极大）
- 关键结果：
  - 垂向约束是主贡献（rough 高程 0.363→0.259；固定 σ=0.10 时 0.049）
  - 横向零速约束在低附着真实侧滑下有害（0.641 vs 基线 0.473）
  - 自适应 S_Y=2.0 在低附着上优于基线（0.425 vs 0.473），但 rough 变差（0.635）→ 单一尺度无法兼顾
- 文档 2 份：消融与敏感性分析、失败案例分析（7 个真实失败案例）
- 阶段 7 判定通过；回环 LOOP-001 明确记为未测试（无闭合路线 + B1）
- 全量测试 62 passed / 1 skipped

## [阶段 8] 2026-12-08 — 论文 Fig.1~11 与中文可视化

- 新增 `visualization/paper_figures.py`：11 张图（结构图 3 + 实验图 7 + 未测试说明 1），统一中文样式与图注（来源/实验号/Git SHA）
- 新增 `scripts/make_figures.py`：读取真实产物（训练历史、测试集推理、实验轨迹、仿真点云）生成图，PNG(150dpi)+PDF
- 实测产出 22 个文件；图 1 目视核对通过（中文无方块、负号正常）
- 修复 2 处问题：`ᵀ`(U+1D40) 缺字 → 改 ASCII；matplotlib 3.11 移除 `boxplot(labels=)` → `tick_labels=`
- 图 11（回环）明确标注「未测试」并说明原因（无闭合路线 + B1），不使用示意数据
- 新增 `tests/python/test_figures.py`（3 项：渲染无缺字、未测试标注、图注来源）
- 文档 2 份：论文图表复现说明、可视化质量检查报告
- 全量测试 65 passed / 1 skipped

## [阶段 9] 2026-12-08 — KITTI Raw / OXTS 真实数据接口

- 新增 `data/kitti.py`：KittiRawAdapter（.bin/OXTS/calib/时间戳解析、ring 与逐点时间估算、速度坐标系变换）
- ring：垂直角在 HDL-64E FOV 内线性分 64 档（标注为估算，非传感器原始字段）
- time：方位角线性映射到扫描周期（假定匀速旋转，标注为估算）
- 速度：OXTS (vf,vl,vu) 经 calib_imu_to_velo 旋转后取 y/z 分量，测试断言模长保持且确实旋转
- 新增 `tests/python/test_kitti_adapter.py`（5 项：元数据/ring与时间合法性/速度变换/缺文件/字段数异常）
- 修复 3 个实现缺陷：夹具 root 重复、时间戳 list 减法、空列表布尔判断；另修正夹具纳秒单位
- 文档 3 份：KITTI_Raw适配器设计、真实数据接口说明、KITTI坐标系与速度标签验证
- 状态如实：接口已实现、真实数据尚未实测；rosbag2 适配器仍为占位（B1）
- 全量测试 70 passed / 1 skipped

## [阶段 10] 2026-12-08 — 最终工程审计与验收

- 审计：19 次提交全部中文、钩子有效、无 pt/pth/npz/bin/png/pdf 入库、无 >300KB 文件、LICENSE 完整、工作区干净
- 交付 4 份最终文档：最终复现验收报告、运行手册、论文与工程差异清单、后续研究建议
- 验收矩阵：阶段 1~9 通过（阶段 9 为接口级）；C++ 编译与真实 KITTI 实测未测试（B1）；回环对比未测试
- README 补充阶段完成情况与一键复现命令
- 提交：验收：完成NHC-LIO全流程复现审计

## [环境配套] 2026-12-08 — ROS 2 安装手册、一键脚本与 C++ 数值对齐工具

- 新增 `docs/environment/ROS2环境安装手册.md`：方案对比、WSL2 装 Ubuntu 22.04、ROS 2/依赖/GTSAM 安装、编译、对齐、FAQ、回滚
- 新增 `environment/ros2/install_ros2_humble.sh`：一键安装（支持 --mirror ustc/tuna、--skip-gtsam），含前置检查与中文日志
- 新增 `environment/ros2/verify_environment.sh`：15 项自检（CMake/GCC/colcon/ros2/rviz2/GTSAM/PCL/Eigen/OpenCV/字体/GPU）
- 新增 `scripts/check_onnx_alignment.py`：生成 64 组对齐样本与 Python 参考输出，并支持比对（阈值显式 1e-6）
- 新增 `tests/cpp/onnx_alignment.cpp` + CMake 目标：C++ 侧 ONNX Runtime 逐样本推理（未编译验证，B1）
- 自检：用 Python 参考输出反向比对，最大误差 0.000e+00（比对器逻辑正确）
- 全量测试 70 passed / 1 skipped

## [独立审阅整改] 2026-12-08 — 物理契约、特权隔离、图表对齐与迁移断链全面修复

- **仿真物理与点云修复**：
  - `simulation/vehicle.py` / `runner.py`：统一右手系 FLU ZYX 约定（`pitch_zyx = -state.pitch`），补齐地形坡度对绝对高程速度的贡献、完整 3D 重力投影（roll/pitch）与刚体角速度映射，消除 `v_up` 标签与位置导数失配；
  - `simulation/sensors.py`：修正 LiDAR 原点漏加地形高程、传感器系点云误用世界方向导致 `points_world` 二次旋转的硬 Bug，二分细化同步纳入障碍物求交。
- **因子、求解器与在线特权隔离**：
  - `factors/adaptive_noise.py` / `nhc_factor.py`：补齐 `NaN`/`Inf` 有限性拦截与负速度（倒车）有界处理；
  - `optimization/pose_graph.py`：修复 LM 阻尼 `lam` 每轮重置 Bug，跨轮保留自适应阻尼并记录最终接受代价；
  - `pipeline/e2e.py`：在线方案（`base`/`nhc_i`/`nhc_ii`/`nhc_iii`/`nhc_i_adaptive`）仅用首帧对准与初始静态零偏前向积分姿态，禁止读取 `t>0` 真值零偏与真值姿态；`_truth_noise_edges` 自适应权重输入改为带噪里程计边的前向 x 速度与相对航向（消除 `rel_gt` 泄漏），且不再伪报 ICP 内点率 1.0。
- **实验、消融、可视化与迁移接口**：
  - `scripts/run_experiment.py` / `run_ablation.py`：诚实标注模拟里程计前端、补充模型 SHA-256 与仿真批次谱系、轨迹 CSV 落盘固定首帧对齐 6DoF 与逐帧误差、消融新增“零速度+自适应”反事实对照；
  - `scripts/make_figures.py` / `paper_figures.py`：修复图 5 跨序列混画（显式按 `sequence` 过滤）、修复图 7/8 未应用首帧对齐矩阵导致的假误差（CSV 与 `评价指标.json` 6 位一致）、图 9 改为 `nhc_iii` 估计位姿拼接并考虑雷达安装偏移；
  - `data/__init__.py` / `data/kitti.py`：公共包改为导出真实 `KittiRawAdapter`；修复 UTC 纳秒共同时间零点、局部 ENU 米制投影、父目录标定发现及直读 OXTS `af/al/au` 与 `wf/wl/wu`；
  - `ros2_ws/src/nhc_lio_runtime/CMakeLists.txt`、`docs/environment/ROS2环境安装手册.md`、`docs/最终复现运行手册.md`：补齐 `onnx_alignment` 安装目标、修正手册相对路径及 6 地形采集命令冲突；`scripts/check_onnx_alignment.py` 改为全测试集均匀抽样覆盖两类测试地形。
- **全流程复跑与回归测试**：
  - 新增 5 组核心回归测试，`pytest` 全量 **75 passed / 1 skipped**；
  - 重跑 6 地形仿真（`sim_20261208_233245`）、数据集质检（38/38 通过）、GPU 1500 轮训练（`NHC-001_full_20261208_233616`，ORT 最大差 1.86e-9）、端到端对比（`NHC-LIO-003_20261208_234906`）、13 条目消融（`ABL-001_20261208_234931`）与 22 份论文图表；
  - 按独立审阅报告第 6 节收紧 `最终复现验收报告.md`、`消融与敏感性分析.md` 与 `论文与工程差异清单.md` 的结论口径。
