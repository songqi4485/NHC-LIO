# 自动化执行状态（AUTOMATION_STATE）

> 会话中断 / IDE 重启后，**先读本文件**，再读 `MASTER_TASK_BOARD.md` 与 `git log`，然后从「下一项自动执行任务」继续。
> 本文件每完成一个阶段必须更新（含 Git SHA 与最近测试结果）。

## 当前状态

| 项 | 值 |
| --- | --- |
| 当前阶段 | 阶段 3：高保真多地形仿真平台（进行中：动力学/地形内核已完成） |
| 阶段 1 | ✅ 通过（含复核） |
| 阶段 2 | ✅ 通过（公式推导、未明确参数、源码映射、集成设计、差异表 全部完成） |
| 最近一次 Git SHA | 本轮仿真内核提交后更新（阶段 2 末为 `5de2fde`） |
| 最近一次测试 | `pytest tests/python -q` → 24 passed, 1 skipped（含 9 项物理一致性测试） |
| 当前阻塞 | B1：无 Ubuntu/ROS 2 → C++ 编译、Gazebo、colcon 集成不可执行（见 `BLOCKERS.md`） |
| 已确认结论 | `gtsam` 无 Windows/py3.12 轮子 → 阶段 6 求解后端按 D-003 走自研 SE(3) GN 复刻 |
| 可用算力 | Windows + Python 3.12 + PyTorch 2.6.0+cu124（RTX 4060 8 GB，CUDA 可用） |
| 论文原文 | `docs/paper/NHC-LIO_...pdf`（11 页）+ 提取文本（本地派生，不入库） |

## 已完成

- 阶段 1：环境审计、Git 规范、LIO-SAM 固定 SHA 快照、7 份文档、工程骨架、冒烟测试。
- 阶段 1 复核：`docs/development/第一阶段成果复核.md`。
- 阶段 2：`docs/paper/论文公式逐项推导.md`、`docs/paper/论文未明确参数与工程选择.md`、
  `docs/design/论文算法与LIO-SAM源码映射.md`、`docs/design/NHC因子图集成设计.md`、
  `docs/design/论文复现差异追踪表.md`。

## 未完成（按优先级）

1. 阶段 3 仿真平台（Gazebo 阻塞 → 按 DECISION_LOG D-002 走 Python 高保真动力学）。
2. 阶段 4 数据接口与采集；阶段 5 NHC-Net 训练 + ONNX；阶段 6 NHC 因子与自适应噪声；
   阶段 7 端到端实验；阶段 8 Fig.1~11；阶段 9 KITTI 适配器；阶段 10 审计。

## 下一项自动执行任务

阶段 3 第二步：实现传感器合成与场景序列
（`sensors.py`：IMU 噪声/零偏/随机游走 + 多线 LiDAR 的 ring/逐点相对时间；
`scenarios.py`：≥4 类地形路线与随机种子；`runner.py` + `scripts/run_simulation.py::main()`：
按场景跑仿真、落盘真值与 rosbag 兼容数据、中文进度输出），随后补 3 份仿真文档并提交
`仿真：完成高保真多地形车辆仿真平台`。

