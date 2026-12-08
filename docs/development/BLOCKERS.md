# 阻塞事项（BLOCKERS）

> 只记录**真正无法自主解决**、且会影响验收结论的事项。普通代码缺陷不在此列。

---

## B1｜无 Ubuntu 发行版与 ROS 2 → C++ 编译 / colcon / Gazebo / RViz2 不可执行

- 状态：**阻塞（等待用户授权）**，已尝试的替代路径见下
- 现象：
  - `wsl -l -v` 仅有 `docker-desktop`，无 Ubuntu；
  - `ros2 / colcon / rosdep / rviz2` 均不存在；无 PCL/GTSAM/Eigen/OpenCV；
  - Windows 侧无 MSVC，MinGW 仅 GCC 6.3.0；
  - Docker Desktop 已安装但引擎 `com.docker.service = Stopped`。
- 已尝试：
  1. 直接 `colcon build`：不可执行（无命令）。
  2. 检查 Docker 方案：引擎未运行；启动 GUI 应用属改变系统状态，按纪律未擅自执行。
  3. 检查 WSL 发行版：无 Ubuntu，安装属系统级变更。
- 影响：
  - 阶段 6 的 C++ 因子只能交付「源码 + 静态审查」，无法给出编译与运行证据；
  - 阶段 3 的 Gazebo 仿真不可用（改走 D-002 的 Python 动力学仿真）；
  - 阶段 7 的「ROS 2 端到端联调」只能以 Python 复刻链路 + C++ 源码就绪的形式交付。
- 需要用户做：按 `docs/environment/ROS2环境安装手册.md` 执行 `wsl --install -d Ubuntu-22.04`（约 2~3 GB，可 `wsl --unregister` 回滚），
  再在 Ubuntu 内运行 `bash environment/ros2/install_ros2_humble.sh`（一键安装 ROS 2 Humble + PCL/GTSAM，约 6~8 GB），
  装好后运行 `bash environment/ros2/verify_environment.sh` 并把输出反馈，用于更新「未测试」项。

## B2｜KITTI 真实数据未下载

- 状态：**按任务书要求暂不下载**（非缺陷）
- 影响：阶段 9 只能声明「接口已实现，真实数据尚未实测」；不得出现任何「KITTI 实测」结论。
- 需要用户做：如需真实数据验证，确认下载范围（建议先 1~2 个 raw drive，约 3~10 GB）。

## B3｜本机 CUDA Toolkit 13.0 与驱动 566.26（支持至 12.7）不匹配

- 状态：**暂不影响**（PyTorch 自带 cu124 运行时正常工作）
- 影响：若后续需要自编译 CUDA 扩展（如自定义 ONNX Runtime GPU Provider），会失败。
- 需要用户做：二选一（升级 NVIDIA 驱动，或安装 CUDA 12.4/12.6 Toolkit）。

## B4｜GTSAM Python 绑定的可获得性未确认

- 状态：待验证（下轮尝试 `pip install gtsam`）
- 影响：若不可用，阶段 6 的仿真链路求解器改为自研 SE(3) GN 求解器（D-003 已备案）。

## B5｜NHC 因子在端到端实验中未显示优势（阶段 7 未收敛项）

- 状态：**已定位并修复**（姿态观测坐标系：必须变换到图初始化帧 ^{-1}T_k$）；仅剩消融矩阵未跑。修复日期 2026-12-08 22:30
- 现象：
  1. 无姿态边时，NHC 在 rough 上略优（2.61 vs 3.90 m），在 low_friction 上明显变差（4.23 vs 1.05 m）；
  2. Oracle（真值区间平均速度）同样不优于基线；
  3. 注入姿态边（真值+噪声 或 陀螺积分）后，全部方案 ATE 退化到 40 m 量级。
- 已尝试（三轮）：
  1. 修 τ（0.2→0.1 s）与 oracle 观测定义 → 残差语义对齐，但结论不变；
  2. 求解器升级 LM（阻尼+步长接受）→ 消除发散，但 NHC 仍不优；
  3. 注入姿态先验（两种来源）→ 出现全局退化，说明姿态边实现/权重有缺陷。
- 影响：阶段 7 只能判「部分通过」；阶段 8 的实验图（Fig.7/8/10/11）需在修复后才有意义。
- 需要做的事（技术）：补「先验+姿态边」最小用例测试、校正姿态残差方向与权重、必要时把速度变量显式纳入图（方案 B）。
- 需要用户做什么：暂无（不涉及系统级操作）；若长期无法解决，将如实记录「该前端条件下 NHC 无效」。
