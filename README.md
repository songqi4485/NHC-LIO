# NHC-LIO 论文自动化复现工程（CY）

围绕论文 **《NHC-LIO: A Novel Vehicle Lidar-Inertial Odometry (LIO) With Reliable Nonholonomic
Constraint (NHC) Factor》** 的完整复现工程：在以固定版本纳入的 LIO-SAM 基座之上，
自主实现 NHC-Net、NHC 因子、自适应噪声与联合优化，并复现论文全部图表。

- 当前阶段：**第一阶段（工程初始化与环境审计）已完成**
- 基础框架：LIO-SAM `ros2` 分支 @ `237878d5...c70c`（BSD-3-Clause，源码快照，不含上游 Git 历史）
- 开发环境：Windows 11（训练/出图）+ WSL2 Ubuntu 22.04 + ROS 2 Humble（编译/运行）——**Ubuntu 尚未安装，待确认**

---

## 一、项目目标

1. **机理忠实**：复现 NHC 因子（车体横向/垂向零速约束）、NHC-Net（10×9 IMU 窗口 → 速度）、
   自适应噪声（随车速与航向变化率调节），以及「无回环高程漂移抑制」「转弯鲁棒性」「回环触发可靠性」三条规律。
2. **工程可控**：所有实验参数在 `main()` 显式声明；单一参数源；运行快照可追溯。
3. **数据可扩展**：先跑通高保真多地形仿真数据，再接入 KITTI / NCLT / UrbanLoco / 自定义车载数据。
4. **产出完整**：论文 11 张核心图 + 6 张统计表 + 扩展可视化（高程漂移、3D 轨迹、噪声演化、误差热力图、零偏收敛、推理耗时）。

---

## 二、基础框架与许可证

| 项 | 内容 |
| --- | --- |
| 上游仓库 | https://github.com/TixiaoShan/LIO-SAM |
| 分支 / 固定 SHA | `ros2` / `237878d58de0e371b95cbcf2944d095a7bd1c70c` |
| 许可证 | BSD-3-Clause（Copyright © 2020 Tixiao Shan，© 2021 Christoph Gruber），原件保留于 `ros2_ws/src/lio_sam/LICENSE` |
| 纳入方式 | 单一提交的源码快照（无上游历史）；`third_party/UPSTREAM_FILES.sha256` 逐文件校验 |
| 版本与来源记录 | `third_party/UPSTREAM_VERSION.md` |
| 使用边界 | 本项目为独立学术复现，非上游官方版本；上游作者不对本项目背书 |

---

## 三、技术栈

| 层 | 技术 |
| --- | --- |
| C++ | C++17、ROS 2 Humble、PCL、GTSAM 4.1（ISAM2）、Eigen、OpenMP、CMake/colcon |
| Python | Python 3.12、PyTorch 2.6（CUDA 12.4 运行时）、NumPy、SciPy、Matplotlib、Open3D |
| 部署 | ONNX（opset 17）+ ONNX Runtime |
| 可视化 | Matplotlib（全中文）、Open3D、RViz2（WSLg） |
| 版本管理 | Git（中文提交钩子 + 中文模板）、SHA-256 快照校验 |

---

## 四、项目目录

```
CY/
├── .githooks/commit-msg        中文提交信息校验钩子
├── .gitignore .gitattributes .gitmessage
├── AGENTS.md  README.md
│
├── docs/
│   ├── paper/                  论文原文、公式推导与符号表
│   ├── design/                 选型报告、系统架构、LIO-SAM 改造点分析
│   ├── environment/            环境检测报告、最终开发环境方案
│   ├── experiments/            实验设计与结果记录
│   ├── development/            开发规范与阶段实施记录
│   └── data/                   KITTI/仿真数据可行性评估
│
├── ros2_ws/src/
│   ├── lio_sam/                LIO-SAM 上游快照（固定 SHA，零改动）
│   ├── nhc_lio_interfaces/     自定义 msg/srv（NhcObservation 等）
│   └── nhc_lio_runtime/        IMU 滑窗 + ONNX 推理 + 观测发布
│
├── python/nhc_lio/
│   ├── data/ models/ training/ evaluation/ visualization/
│
├── scripts/                    check_env.py 等一键脚本
├── environment/                ros2 / docker / python 环境定义
├── data/{raw,processed,interim}   数据集（不入库）
├── checkpoints/                模型权重（不入库）
├── tests/{python,cpp,integration}
├── runs/                       每次实验的时间戳归档（仅元数据入库）
├── results/                    图表/表格/轨迹/地图/报告（产物不入库）
└── third_party/                上游来源记录与校验清单
```

---

## 五、环境要求

| 项 | 要求 | 本机实测 |
| --- | --- | --- |
| 操作系统 | Windows 11 + WSL2（Ubuntu 22.04） | Windows 11 25H2（26200.8457）✅ / **Ubuntu 未安装** ❌ |
| CPU / 内存 | ≥ 8 核 / ≥ 16 GB | i9-14900HX 24C32T / 31.71 GB ✅ |
| GPU | NVIDIA，≥ 6 GB 显存（训练） | RTX 4060 Laptop 8 GB，驱动 566.26 ✅ |
| ROS 2 | Humble（Ubuntu 22.04） | 未安装 ❌ |
| C++ 依赖 | PCL、GTSAM 4.1、Eigen、OpenCV、GCC 11 | 未安装 ❌ |
| Python | ≥ 3.10，PyTorch + CUDA | 3.12.10 + torch 2.6.0+cu124 ✅ |
| 磁盘 | ≥ 50 GB 可用（数据另计） | C: 136.9 GB / D: 222.1 GB ✅ |

详细审计见 [`docs/environment/环境检测报告.md`](docs/environment/环境检测报告.md)，
补齐方案与确认清单见 [`docs/environment/最终开发环境方案.md`](docs/environment/最终开发环境方案.md)。

---

## 六、编译与运行

### 6.1 环境自检（Windows，只读）

```powershell
python scripts/check_env.py
python scripts/check_env.py --output docs/environment/自动检测结果.md
python -m pytest tests/python -v
```

### 6.2 编译 LIO-SAM（WSL2 Ubuntu 22.04，需先完成环境补齐）

```bash
source /opt/ros/humble/setup.bash
cd /mnt/d/APP/Graduate/CY/ros2_ws
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

### 6.3 运行（第二阶段起）

```bash
# 统一实验入口：参数在 main() 中显式声明并生成 params_resolved.yaml
python scripts/run_experiment.py --config experiments/phase2_baseline.yaml
ros2 launch nhc_lio_runtime experiment.launch.py params_file:=runs/run_<ts>/params_resolved.yaml
```

> launch 文件只负责节点启动与参数传递，**不设置任何参数默认值**；JSON 快照仅用于记录。

---

## 七、开发路线

| 阶段 | 内容 | 状态 |
| --- | --- | --- |
| 1 | 环境审计、Git 规范、上游快照固定、架构与改造分析、KITTI 可行性 | ✅ 已完成 |
| 2 | 环境补齐（Ubuntu/ROS 2/PCL/GTSAM）、LIO-SAM 基线跑通、参数中心化重构 | ⏳ 待环境授权 |
| 3 | 仿真多地形数据生成、NHC-Net 训练、ONNX 导出与一致性校验 | ⏳ |
| 4 | NHC 因子与自适应噪声接入（雅可比有限差分校验 <1e-5） | ⏳ |
| 5 | 三组对照实验（基线 / +NHC / +自适应），论文 11 图 6 表复现 | ⏳ |
| 6 | 一键复现脚本、回归测试、文档收尾 | ⏳ |

---

## 八、当前完成进度（第一阶段验收）

| 验收项 | 状态 | 证据 |
| --- | --- | --- |
| Git 仓库正常 | ✅ | `main` 分支，历史完整，无远端 |
| 中文提交检查生效 | ✅ | 临时仓库 3 用例（中文通过 / 英文拒绝 / 类型拒绝） |
| 项目目录结构完整 | ✅ | 35 个目录 + 占位文件，`pytest` 结构测试通过 |
| Python / C++ 工程骨架 | ✅ | `python/nhc_lio`（6 个包 + 中文绘图样式模块）可导入；`nhc_lio_interfaces`（msg + 构建脚本）与 `nhc_lio_runtime`（节点源码 + launch）静态校验通过 |
| LIO-SAM 版本固定 | ✅ | SHA 校验 + 36 条 SHA-256 清单 |
| 许可证完整保留 | ✅ | `ros2_ws/src/lio_sam/LICENSE` 原样 |
| 环境检测报告 | ✅ | `docs/environment/环境检测报告.md` |
| 技术架构报告 | ✅ | `docs/design/系统技术架构.md` |
| 改造点分析 | ✅ | `docs/design/LIO-SAM源码改造点分析.md` |
| KITTI 适配方案 | ✅ | `docs/data/KITTI数据可行性评估.md` |
| 工程测试 | ⚠️ 部分 | Python/Git 全通过（15 passed / 1 skipped），C++/ROS 2 因环境缺失阻塞并已记录 |
| README 完整 | ✅ | 本文件 |
| 报告全中文 | ✅ | 全部 7 份阶段文档 |

### 已知阻塞（需确认后推进）

1. **无 Ubuntu 发行版** → ROS 2 全链路不可执行（`wsl --install -d Ubuntu-22.04`）。
2. **无 ROS 2 / PCL / GTSAM** → 无法编译 LIO-SAM（apt 安装，含 GTSAM 4.1 PPA）。
3. **缺 `onnx` / `open3d`** → 模型导出与 3D 渲染（pip 安装）。
4. **本机 CUDA Toolkit 13.0 高于驱动支持（12.7）** → 自编译 CUDA 扩展需先决策（不影响 PyTorch）。

---

## 九、Git 规范

- 提交信息一律中文，格式 `<类型>: <中文说明>`，类型：初始化 / 功能 / 修复 / 测试 / 可视化 / 文档 / 重构 / 性能 / 配置 / 构建 / 实验 / 数据 / 发布 / 合并 / 回滚 / 依赖 / 安全 / 样式 / 杂项。
- 首次克隆后执行一次：

```bash
git config core.hooksPath .githooks
git config commit.template .gitmessage
```

- 入库边界：源码、配置、测试、文档、脚本、参数快照/指标/小结；**不入库**：数据集、权重、点云/图像/PDF、编译产物、运行日志。
- 禁止 `reset --hard` / `rebase` 破坏历史；禁止合并上游英文历史（上游以快照方式纳入）。
- 文本统一 UTF-8 + LF（`.gitattributes` 强制），Windows/WSL 双端一致。

---

## 十、文档索引

| 文档 | 用途 |
| --- | --- |
| [环境检测报告](docs/environment/环境检测报告.md) | 本机实测环境（硬件/WSL/Docker/ROS/Python/字体） |
| [最终开发环境方案](docs/environment/最终开发环境方案.md) | 推荐方案、缺口清单、安装步骤、待确认事项 |
| [基础仓库选型报告](docs/design/基础仓库选型报告.md) | 为何选 LIO-SAM ros2 固定 SHA，许可证合规分析 |
| [系统技术架构](docs/design/系统技术架构.md) | 分层架构、模块职责、参数链、接口契约、里程碑 |
| [LIO-SAM 源码改造点分析](docs/design/LIO-SAM源码改造点分析.md) | 逐函数定位、NHC 因子注入点、参数冲突与重构方案 |
| [KITTI 数据可行性评估](docs/data/KITTI数据可行性评估.md) | ring/time 生成、OXTS 标签、坐标系、数据划分 |
| [第一阶段实施记录](docs/development/第一阶段实施记录.md) | 时间线、测试结果、偏差决策、遗留问题、二阶段建议 |
