# 上游基础代码版本记录（LIO-SAM）

本文件记录 `ros2_ws/src/lio_sam/` 目录中**第三方基础代码**的来源、版本与完整性校验信息。
本项目以「固定 SHA 的源码快照」方式纳入上游代码，**不导入上游 Git 历史**，
仅保留上游许可证与作者版权信息，所有二次开发通过本项目自身的 Git 仓库追溯。

---

## 一、来源信息

| 项目 | 内容 |
| --- | --- |
| 仓库名称 | LIO-SAM（Lidar Inertial Odometry via Smoothing and Mapping） |
| 仓库地址 | https://github.com/TixiaoShan/LIO-SAM |
| 获取分支 | `ros2` |
| 固定提交 SHA | `237878d58de0e371b95cbcf2944d095a7bd1c70c` |
| 上游提交标题 | Rename mapOptmization.cpp to mapOptimization.cpp (#585) |
| 上游提交作者 | sleeping112 \<3260279247@qq.com\> |
| 上游提交时间 | 2026-11-28T01:14:19+08:00 |
| 获取时间（本地） | 2026-12-08 21:12:16 +08:00 |
| 获取方式 | `git clone --depth 1 --branch ros2`（浅克隆），并校验 `HEAD == 固定 SHA` |
| 快照大小 | 36 个文件，65.49 MB（其中 `config/doc/` 下的演示图与论文 PDF 约 64 MB） |
| 许可证 | BSD-3-Clause（`ros2_ws/src/lio_sam/LICENSE`，Copyright (c) 2020 Tixiao Shan, 2021 Christoph Gruber） |
| 上游 README 声明 | 实测于 Ubuntu 22.04 + ROS 2 Humble（同时声明可在 Foxy / Galactic + Ubuntu 20.04 上使用） |

> 注：`git ls-remote` 显示 `refs/heads/ros2` 在获取时刻的 HEAD 恰为上述 SHA，
> 因此本次快照与「分支 ros2 指定版本」完全一致，未发生版本漂移。

## 二、完整性校验

- 校验清单：`third_party/UPSTREAM_FILES.sha256`（36 条，SHA-256，路径相对 `ros2_ws/src/lio_sam/`）。
- 校验方法（Windows PowerShell）：

```powershell
$src = "D:\APP\Graduate\CY\ros2_ws\src\lio_sam"
Get-Content "D:\APP\Graduate\CY\third_party\UPSTREAM_FILES.sha256" | ForEach-Object {
    $hash, $rel = $_ -split '\s{2}', 2
    $actual = (Get-FileHash (Join-Path $src $rel) -Algorithm SHA256).Hash.ToLower()
    if ($actual -ne $hash) { "不一致: $rel" }
}
```

- 校验方法（Linux / WSL）：

```bash
cd ros2_ws/src/lio_sam && sha256sum -c ../../../third_party/UPSTREAM_FILES.sha256
```

## 三、快照内容清单（顶层）

| 路径 | 说明 | 是否入库 |
| --- | --- | --- |
| `LICENSE` | 上游 BSD-3-Clause 许可证（原件，未修改） | 是 |
| `README.md` | 上游说明文档（原件，未修改） | 是 |
| `CMakeLists.txt` / `package.xml` | ament_cmake 构建与依赖声明 | 是 |
| `include/lio_sam/utility.hpp` | `ParamServer` 参数服务器与公共数据结构 | 是 |
| `src/imageProjection.cpp` | 点云去畸变与距离图像投影 | 是 |
| `src/featureExtraction.cpp` | 角点/面点特征提取 | 是 |
| `src/imuPreintegration.cpp` | IMU 预积分、零偏估计与高频位姿传播 | 是 |
| `src/mapOptimization.cpp` | 关键帧管理、GTSAM 因子图与回环优化 | 是 |
| `launch/run.launch.py` | 单文件启动 4 个节点 + RViz2 | 是 |
| `config/params.yaml` | 参数默认值（KITTI 风格标定） | 是 |
| `config/rviz2.rviz`、`config/robot.urdf.xacro` | 可视化与机器人描述 | 是 |
| `msg/CloudInfo.msg`、`srv/SaveMap.srv` | 自定义消息与服务 | 是 |
| `config/doc/*.gif|*.png|*.pdf` | 上游演示素材与论文 PDF（约 64 MB） | **否**（`.gitignore` 排除二进制与 PDF，本地保留，可由固定 SHA 重新获取） |
| `config/doc/kitti2bag/kitti2bag.py` | 上游 KITTI→rosbag 转换脚本（ROS1 时代） | 是 |
| `Dockerfile`、`docker-compose.yaml` | 上游容器化构建配方（Humble + jammy + GTSAM 4.1 PPA） | 是 |
| `.github/stale.yml` | 上游 issue 机器人配置 | 是 |

## 四、上游依赖（依据 `package.xml`、`CMakeLists.txt`、`Dockerfile` 实测）

- 构建工具：`ament_cmake`、`rosidl_default_generators`、`rosidl_default_runtime`
- ROS 2 运行时：`rclcpp`、`rclpy`、`std_msgs`、`sensor_msgs`、`nav_msgs`、`geometry_msgs`、
  `visualization_msgs`、`tf2`、`tf2_ros`、`tf2_eigen`、`tf2_geometry_msgs`、`tf2_sensor_msgs`
- 点云与视觉：`pcl_conversions`、`pcl_msgs`、`PCL`（全量）、`OpenCV`（`cv_bridge`）
- 优化后端：`GTSAM`（上游 Dockerfile 采用 `ppa:borglab/gtsam-release-4.1` + `libgtsam-dev libgtsam-unstable-dev`）
- 数学库：`Eigen3`、`OpenMP`
- 运行期附加包（上游 Dockerfile 安装）：`ros-humble-navigation2`、`ros-humble-robot-localization`、
  `ros-humble-robot-state-publisher`、`ros-humble-perception-pcl`、`ros-humble-pcl-msgs`、
  `ros-humble-vision-opencv`、`ros-humble-xacro`、`python3-colcon-common-extensions`
- 硬件前提（上游 README）：需要 **9 轴 IMU**（提供 roll/pitch/yaw 初值），建议 ≥200 Hz；LIO-SAM 依赖 GPS 因子实现全局一致。

## 五、本项目对上游代码的处理原则

1. **本阶段零修改**：源码随快照原样入库，未改动任何算法与参数，便于后续 diff 审查。
2. **不导入上游历史**：`ros2_ws/src/lio_sam/.git` 已剔除，历史追溯依赖本文件 + SHA + 校验清单。
3. **许可证保留**：`LICENSE` 原样保留；二次开发文件中须保留原版权声明并注明修改。
4. **命名空间隔离**：后续自研节点统一以 `nhc_lio_` 前缀命名，避免与上游 `lio_sam_*` 可执行文件混淆。
5. **升级策略**：仅在确有需要时整体升级 SHA，并同步更新本文件、校验清单与改造点分析报告。

## 六、重新获取方式（可复现）

```bash
git clone --depth 1 --branch ros2 https://github.com/TixiaoShan/LIO-SAM.git lio_sam_upstream
cd lio_sam_upstream
git rev-parse HEAD   # 必须等于 237878d58de0e371b95cbcf2944d095a7bd1c70c
```

若上游分支已前进，可按 SHA 精确检出：

```bash
git init lio_sam_pin && cd lio_sam_pin
git remote add origin https://github.com/TixiaoShan/LIO-SAM.git
git fetch --depth 1 origin 237878d58de0e371b95cbcf2944d095a7bd1c70c
git checkout FETCH_HEAD
```
