# NHC-LIO 论文自动化复现项目（CY）

本仓库用于复现《NHC-LIO: A Novel Vehicle Lidar-Inertial Odometry (LIO) With Reliable
Nonholonomic Constraint (NHC) Factor》的完整流程：先以高保真多地形仿真数据跑通全链路，
再逐步接入 KITTI / NCLT / UrbanLoco / 自定义车载数据。

- **主线实现**：纯 Python 模块化架构（NHC-net、因子图、自适应噪声、评估与可视化）。
- **ROS 2 侧**：保留 `lio_sam` 基线、`nhc_lio_interfaces` 消息接口与 `nhc_lio_runtime`
  在线运行节点，用于后续 `rosbag` 回放与实车验证。
- **产出**：论文全部核心图（图 1~图 11）、统计表（表 I~表 VI）与扩展可视化，统一落入
  `results/` 与 `runs/`，**不入库**。

---

## 一、目录结构

```
CY/
├── .git/                     Git 仓库元数据
├── .githooks/
│   └── commit-msg            中文提交信息校验钩子（<类型>: <中文说明>）
├── .gitignore                忽略规则（数据、权重、实验产物）
├── .gitattributes            LF 统一 / 二进制识别
├── .gitmessage              中文提交信息模板
├── README.md                 项目说明（本文件）
│
├── docs/                     文档中心
│   ├── paper/                论文原文、公式推导、符号表与阅读笔记
│   ├── design/               架构设计、模块划分、因子图与流程图
│   ├── environment/          环境搭建（ROS 2 / CUDA / Python / Docker）
│   ├── experiments/          实验设计、参数表、结果记录与回归对比
│   └── development/          开发规范、编码风格、调试与排错手册
│
├── ros2_ws/                  ROS 2 工作空间
│   └── src/
│       ├── lio_sam/          基线 LIO-SAM 源码（对照实验）
│       ├── nhc_lio_interfaces/ NHC-LIO 自定义 msg/srv 接口
│       └── nhc_lio_runtime/  NHC-LIO 在线运行节点（C++/Python）
│
├── python/                   Python 主实现
│   └── nhc_lio/
│       ├── data/             数据接入与数据集封装（仿真 / KITTI / NCLT / UrbanLoco）
│       ├── models/           NHC-net 网络结构与损失
│       ├── training/         训练流程、学习率调度与检查点管理
│       ├── evaluation/       指标计算（ATE/RPE/漂移）与统计表生成
│       └── visualization/    全中文绘图（论文图复现与扩展可视化）
│
├── scripts/                  一键脚本（环境检查、训练、评估、绘图、批量实验）
│
├── environment/              环境定义文件
│   ├── ros2/                 ROS 2 依赖清单与 colcon 配置
│   ├── docker/               Dockerfile 与 compose
│   └── python/               requirements / conda 环境
│
├── data/                     数据区（**不入库**）
│   ├── raw/                  原始数据（rosbag、IMU、点云、真值轨迹）
│   ├── processed/            处理后数据（去偏置 IMU、关键帧、标签）
│   └── interim/              中间缓存（特征、切片、临时张量）
│
├── checkpoints/              模型权重（**不入库**）
│
├── tests/                    测试
│   ├── python/               pytest 单元测试（雅可比数值校验、噪声截断等）
│   ├── cpp/                  C++ 单元测试（gtest）
│   └── integration/          端到端集成测试与冒烟验证
│
├── runs/                     每次实验的时间戳归档目录（**不入库**）
│
└── results/                  实验产物（**不入库**）
    ├── figures/
    │   ├── 论文图复现/        论文图 1~图 11
    │   ├── 轨迹对比/          GT / LIO-SAM / NHC-LIO 轨迹叠加
    │   ├── 误差分析/          APE、误差热力图、高程漂移时序
    │   └── 点云地图/          建图结果与局部放大
    ├── tables/               表 I~表 VI 与扩展指标表
    ├── trajectories/         轨迹文件（TUM / KITTI 格式）
    ├── maps/                 点云地图（pcd / ply）
    └── reports/              自动生成的实验报告（Markdown / HTML）
```

> 说明：Git 不跟踪空目录，所有空目录内均放置 `.gitkeep` 占位文件；
> `data/`、`checkpoints/`、`runs/`、`results/` 下的真实内容被 `.gitignore` 屏蔽。

---

## 二、Git 规范

### 1. 提交信息（强制中文）

格式：`<类型>: <中文说明>`，类型取自：
`初始化`、`功能`、`修复`、`测试`、`可视化`、`文档`、`重构`、`性能`、`配置`、`构建`、
`实验`、`数据`、`发布`、`合并`、`回滚`、`依赖`、`安全`、`样式`、`杂项`。

示例：

```
初始化: 构建 NHC-LIO 项目骨架与 Git 规范
功能: 实现 NHC 因子残差与解析雅可比
修复: 修正自适应 NHC 噪声在静止状态下的奇异问题
可视化: 复现论文图 5 转弯段自适应噪声对比
```

### 2. 钩子与模板安装（首次克隆后执行一次）

```bash
git config core.hooksPath .githooks   # 启用中文提交信息校验
git config commit.template .gitmessage # 启用中文提交模板
```

`.githooks/commit-msg` 会拒绝：空提交信息、非白名单类型、缺少中文说明、
标题过长（超过 200 字节）以及误提交模型权重 / 数据集产物（`.pt/.pth/.npz/.bag/.pcd` 等）。
如需临时绕过：`git commit --no-verify`（**不推荐**）。

### 3. 入库边界

- **入库**：源码、配置、测试、文档、脚本、接口定义。
- **不入库**：`data/` 数据集、`checkpoints/` 权重、`runs/` 运行记录、`results/` 图表与报告、
  `*.pt/*.pth/*.npz/*.png/*.bag/*.pcd` 等大文件与产物。
- 每次实验严格按时间戳目录 `runs/run_YYYYMMDD_HHMMSS/` 独立归档，避免相互覆盖。

---

## 三、环境与运行（占位，随实现推进补充）

| 子系统 | 位置 | 状态 |
| ------ | ---- | ---- |
| Python 主实现 | `python/nhc_lio` | 待实现 |
| ROS 2 运行时 | `ros2_ws/src` | 待实现 |
| 环境定义 | `environment/` | 待补充 |
| 测试 | `tests/` | 待补充 |

计划流程：

1. 仿真数据生成与预处理（`python/nhc_lio/data`）→ `data/processed`
2. NHC-net 训练（`python/nhc_lio/training`）→ `checkpoints/`
3. 因子图优化与轨迹输出（`ros2_ws` 与 Python 后端）→ `results/trajectories`
4. 评估与全中文可视化（`python/nhc_lio/evaluation`、`visualization`）→ `results/figures`、`results/tables`
5. 归档实验记录（`runs/run_YYYYMMDD_HHMMSS`）→ `results/reports`

---

## 四、约定

- 文本文件统一 UTF-8、LF 换行；Windows 路径统一使用 `pathlib.Path`。
- 终端输出与全部图表均使用中文；Matplotlib 中文字体回退链
  `['Microsoft YaHei', 'SimHei', 'SimSun', 'DejaVu Sans']`，并设置 `axes.unicode_minus = False`。
- 训练 / 验证 / 测试按**完整行驶序列**隔离，严禁跨序列随机切片造成数据泄漏。
- 所有实验参数在 `main()` 中显式声明，下游模块不得隐藏硬编码超参。
