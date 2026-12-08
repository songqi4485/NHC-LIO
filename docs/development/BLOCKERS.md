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
- 需要用户做：确认执行 `wsl --install -d Ubuntu-22.04`（约 2~3 GB，可用 `wsl --unregister` 回滚），
  随后 apt 安装 `ros-humble-desktop` 及 PCL/GTSAM（约 6~8 GB）。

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
