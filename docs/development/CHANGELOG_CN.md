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
