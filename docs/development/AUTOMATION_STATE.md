# 自动化执行状态（AUTOMATION_STATE）

> 会话中断 / IDE 重启后，**先读本文件**，再读 `MASTER_TASK_BOARD.md` 与 `git log`，然后从「下一项自动执行任务」继续。
> 本文件每完成一个阶段必须更新（含 Git SHA 与最近测试结果）。

## 当前状态

| 项 | 值 |
| --- | --- |
| 当前阶段 | 阶段 4：数据采集、标签与统一接口（下一轮） |
| 阶段 1 | ✅ 通过（含复核） |
| 阶段 2 | ✅ 通过（公式推导、未明确参数、源码映射、集成设计、差异表 全部完成） |
| 阶段 3 | ✅ 通过（8 类地形 + 动力学 + IMU/LiDAR + 场景/运行器 + 3 份文档） |
| 最近一次 Git SHA | 阶段 3 提交后更新（阶段 2 末为 `5de2fde`） |
| 最近一次测试 | `pytest tests/python -q` → 29 passed, 1 skipped（9 项物理 + 5 项传感器/运行器） |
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

1. 阶段 4 数据接口与采集；阶段 5 NHC-Net 训练 + ONNX；阶段 6 NHC 因子与自适应噪声；
   阶段 7 端到端实验；阶段 8 Fig.1~11；阶段 9 KITTI 适配器；阶段 10 审计。

## 下一项自动执行任务

阶段 4：统一数据接口与训练样本生成
（`DatasetAdapter`/`SimulationAdapter`/`KittiRawAdapter`/`Rosbag2Adapter`、`SequenceMetadata`、
10×9 滑窗与 (v_lat,v_up) 标签、序列级划分、质量检查报告），
完成后提交 `数据：完成仿真数据采集与标签生成`。

