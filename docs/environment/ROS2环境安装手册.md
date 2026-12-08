# ROS 2 Humble 环境安装手册（解除阻塞 B1）

- 目标：在**工位电脑**上装出可编译/运行 LIO-SAM 的 ROS 2 环境，完成「C++ 编译 + C++↔Python 数值对齐」
- 适用：Windows 11 + WSL2（本机已验证 WSL 2.7.3.0、内核 6.6.114.1、WSLg 1.0.73，**仅缺 Ubuntu 发行版**）
- 原则：**不升级系统驱动、不改全局环境变量**；全部操作在 WSL 发行版或容器内完成
- 预计：下载 **2~4 GB**、磁盘 **8~12 GB**、耗时 **20~60 分钟**（取决于公司网络）

---

> **环境装在哪里？** ROS 2 / Ubuntu / Docker 都不放进 CY，只有工程文件与实验产物在 CY 内。
> 具体边界与推荐路径见 [环境与工程目录边界](环境与工程目录边界.md)。

## 一、先选方案

| 方案 | 适用 | 优点 | 代价 |
| --- | --- | --- | --- |
| **A. WSL2 + Ubuntu 22.04 + ROS 2 Humble**（推荐） | 有管理员权限、可装 WSL 发行版 | 与上游 LIO-SAM 实测环境一致；GPU 直通已就绪；WSLg 可直接显示 RViz2 | 约 10~15 GB 磁盘 |
| B. Docker Desktop + 上游 `Dockerfile` | 无管理员权限 / 不想动 WSL | 完全隔离、可整镜像回滚；本仓库已附上游 Dockerfile | 需先启动 Docker Desktop（当前 `com.docker.service = Stopped`）；拉镜像 4~6 GB |
| C. 双系统 Ubuntu 22.04 | 需要真实 GPU 性能 | 最接近生产 | 需重装分区，风险高，**不建议** |

> 本手册按方案 A 展开；方案 B 见 §7。

---

## 二、第一步：在 Windows 侧安装 Ubuntu 22.04（约 2~3 GB 下载）

### 2.1 前置检查（PowerShell，只读）

```powershell
wsl --version          # 需 ≥ 2.0（本机 2.7.3.0 ✅）
wsl -l -v              # 当前只有 docker-desktop，无 Ubuntu
Get-CimInstance Win32_OptionalFeature -Filter "Name='VirtualMachinePlatform' or Name='Microsoft-Windows-Subsystem-Linux'" |
  Select-Object Name, InstallState    # 均应为 1（已启用）
```

### 2.2 安装（管理员 PowerShell）

```powershell
wsl --install -d Ubuntu-22.04
```

- 首次会提示创建 **Linux 用户名/密码**（与 Windows 账号无关，记牢）；
- 若提示 "已安装的发行版需要重启"，**重启一次**再继续；
- 安装完自检：

```powershell
wsl -l -v                       # 期望：Ubuntu-22.04  Running  2
wsl -d Ubuntu-22.04 -- lsb_release -a    # 期望 Ubuntu 22.04.x LTS
wsl -d Ubuntu-22.04 -- nvidia-smi        # 期望看到 RTX 4060（GPU 直通）
wsl -d Ubuntu-22.04 -- ls /mnt/d/APP/Graduate/CY   # 期望能看到工程目录
```

### 2.3 建议的两项资源设置（可选但推荐）

```ini
# %USERPROFILE%\.wslconfig
[wsl2]
memory=16GB          # 机器 32 GB，留给 Windows 训练/浏览器
processors=16        # i9-14900HX 共 32 线程
swap=8GB
```

```powershell
wsl --shutdown       # 让 .wslconfig 生效，再重新进入 Ubuntu
```

**磁盘说明**：Ubuntu 默认装在 C 盘（`%LOCALAPPDATA%\Packages\...`）。若 C 盘紧张（本机剩 136.9 GB，够用），
可暂不迁移；后续可用 `wsl --export` / `--import` 迁到 D 盘（见 §8）。

---

## 三、第二步：在 Ubuntu 内安装 ROS 2 Humble 与依赖（约 2~4 GB）

### 3.1 一键脚本（仓库内已提供）

```bash
cd /mnt/d/APP/Graduate/CY
bash environment/ros2/install_ros2_humble.sh            # 官方源
# 若 packages.ros.org / GitHub 很慢或不通：
bash environment/ros2/install_ros2_humble.sh --mirror ustc
```

脚本会依次完成：基础工具 → ROS 2 apt 源（优先 `ros2-apt-source`，失败回退经典 key）→
`ros-humble-desktop` + `ros-dev-tools` → LIO-SAM 依赖（PCL/OpenCV/xacro/nav2/robot_localization）→
GTSAM 4.1（`ppa:borglab/gtsam-release-4.1`）→ `fonts-noto-cjk` → 写入 `~/.bashrc` → 自检。

### 3.2 手动分步（想逐步确认时用）

```bash
# ① 基础工具
sudo apt update && sudo apt install -y curl gnupg lsb-release software-properties-common

# ② ROS 2 apt 源（新版推荐方式）
export ROS_APT_SOURCE_VERSION=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
  | grep -F "tag_name" | awk -F\" '{print $4}')
curl -L -o /tmp/ros2-apt-source.deb \
  "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.jammy_all.deb"
sudo dpkg -i /tmp/ros2-apt-source.deb && sudo apt update

# ③ ROS 2 Humble
sudo apt install -y ros-humble-desktop ros-dev-tools

# ④ LIO-SAM 依赖
sudo apt install -y ros-humble-perception-pcl ros-humble-pcl-msgs ros-humble-vision-opencv \
                    ros-humble-xacro ros-humble-navigation2 ros-humble-robot-localization \
                    ros-humble-robot-state-publisher libpcl-dev libeigen3-dev libopencv-dev

# ⑤ GTSAM 4.1（与上游 Dockerfile 一致）
sudo add-apt-repository -y ppa:borglab/gtsam-release-4.1
sudo apt update && sudo apt install -y libgtsam-dev libgtsam-unstable-dev

# ⑥ 中文字体 + 环境变量
sudo apt install -y fonts-noto-cjk
echo 'source /opt/ros/humble/setup.bash' >> ~/.bashrc
source /opt/ros/humble/setup.bash
```

### 3.3 自检

```bash
bash /mnt/d/APP/Graduate/CY/environment/ros2/verify_environment.sh
```

期望输出 15 项全部 ✅，并打印 GTSAM / PCL 版本。任何 ❌ 都按提示补装后重跑。

---

## 四、第三步：编译并运行 LIO-SAM（含 NHC 因子）

```bash
source /opt/ros/humble/setup.bash
cd /mnt/d/APP/Graduate/CY/ros2_ws
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

- **首次编译约 2~5 分钟**（4 个节点）；若在 `/mnt/d`（9p 文件系统）上明显更慢（>8 分钟），
  改用「源码在 D 盘、构建目录在 ext4」：

```bash
mkdir -p ~/ros2_ws/src && ln -sfn /mnt/d/APP/Graduate/CY/ros2_ws/src/lio_sam ~/ros2_ws/src/lio_sam
# 其余两个自研包同理，然后 cd ~/ros2_ws && colcon build
```

- 用 KITTI 或仿真 rosbag 回放验证（本工程已生成 `data/raw/simulation/*/sim.npz`，
  需先转成 rosbag2，转换脚本见阶段 9 后续工作）。
- **NHC 因子补丁尚未应用**：应用方法见 `docs/algorithm/NHC-LIO集成补丁说明.md`
  （应用后需重算 `third_party/UPSTREAM_FILES.sha256`）。

---

## 五、GTSAM 备选：源码编译 4.1.1（PPA 不可用时）

```bash
sudo apt install -y cmake libboost-all-dev libtbb-dev
cd ~ && git clone --branch 4.1.1 --depth 1 https://github.com/borglab/gtsam.git
cd gtsam && mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DGTSAM_BUILD_UNSTABLE=ON -DGTSAM_USE_SYSTEM_EIGEN=ON
make -j"$(nproc)" && sudo make install && sudo ldconfig
pkg-config --modversion gtsam      # 期望 4.1.1
```

> 上游 LIO-SAM 对 GTSAM 版本敏感（README 明确要求 4.1），**不要**用 4.2+ 替代。

---

## 六、C++↔Python 数值对齐（本阶段验收项）

目标：同一份 10×9 输入，C++（ONNX Runtime）与 Python（PyTorch/ORT）输出差 < 1e-6。

```bash
# ① Python 侧：导出对齐样本 + 参考输出（Windows 或 WSL 均可）
python scripts/check_onnx_alignment.py --prepare
#   生成 tests/cpp/alignment_inputs.txt（每行 90 个数）与 alignment_python_outputs.txt

# ② C++ 侧：编译对齐工具（在 Ubuntu）
cd /mnt/d/APP/Graduate/CY/ros2_ws
colcon build --symlink-install --packages-select nhc_lio_runtime \
  --cmake-args -DNHC_ENABLE_ONNX_INFERENCE=ON -DBUILD_TESTING=ON
# 若未装 onnxruntime：sudo apt install -y libonnxruntime-dev（或从官网下载 release 解压并设 onnxruntime_DIR）

# ③ 运行并比对（当前目录为 ros2_ws，仓库根为 ..）
./install/nhc_lio_runtime/lib/nhc_lio_runtime/onnx_alignment \
  ../checkpoints/nhc_net_full.onnx ../tests/cpp/alignment_inputs.txt cpp_out.txt
python3 ../scripts/check_onnx_alignment.py --compare cpp_out.txt
```

预期末行：`数值对齐通过：最大绝对误差 = x.xxxe-07（阈值 1e-06）`。

> 说明：C++ 对齐工具 `tests/cpp/onnx_alignment.cpp` 与 CMake 目标是**本轮新写、尚未编译验证**的，
> 需在装好环境的机器上首次编译时按报错微调（ONNX Runtime 版本/头文件路径差异最常见）。

---

## 七、方案 B：Docker 备选（无管理员权限时）

```powershell
Start-Process "C:\Program Files\Docker\Docker\Docker Desktop.exe"
docker build -f ros2_ws/src/lio_sam/Dockerfile -t nhc-lio:humble-jammy .
docker run -it --rm -v D:\APP\Graduate\CY:/workspace/CY nhc-lio:humble-jammy
```

容器内直接 `source /opt/ros/humble/setup.bash` 即可编译；GPU 容器需 `--gpus all`（本机未验证 nvidia runtime）。

---

## 八、常见问题

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `wsl --install` 报 0x800701bc | WSL 内核未更新 | `wsl --update` 后重试 |
| `packages.ros.org` 超时 | 公司网络限制 | 用 `--mirror ustc`，或配 `http_proxy` 环境变量 |
| `add-apt-repository ppa:borglab/...` 报签名错误 | PPA 网络/密钥问题 | 按 §5 源码编译 GTSAM |
| `colcon build` 找不到 `PCL`/`GTSAM` | 依赖未装全 | 重跑 §3.2 的 ④⑤ 与 `verify_environment.sh` |
| RViz2 中文显示方块 | 缺 CJK 字体 | `sudo apt install fonts-noto-cjk`，或挂载 Windows 字体 |
| 编译极慢 | `/mnt/d` 9p 文件系统 | 按 §4 把构建目录放到 `~/ros2_ws` |
| WSL 占用内存过高 | 未限制 | 按 §2.3 写 `.wslconfig` 后 `wsl --shutdown` |
| 磁盘不足 | 发行版在 C 盘 | `wsl --export` 备份 → `wsl --unregister` → `wsl --import` 到 D 盘 |

## 九、回滚方式

- 只回滚 Ubuntu：`wsl --unregister Ubuntu-22.04`（**会删除该发行版全部数据**，先备份工程内产物）；
- 只回滚某包：`sudo apt remove --purge ros-humble-desktop && sudo apt autoremove`；
- 回滚镜像（方案 B）：`docker rmi nhc-lio:humble-jammy`；
- 本工程仓库不受影响（所有构建产物都在 `ros2_ws/build|install|log`，已被 `.gitignore` 排除）。

## 十、装好后请告诉我

1. `verify_environment.sh` 的完整输出（含 GTSAM/PCL 版本）；
2. `colcon build` 的结束状态（4 个可执行文件是否生成）；
3. `onnx_alignment` 的对齐误差。

我会据此把阶段 7/9 中标为「未测试」的三项（C++ 编译、C++↔Python 对齐、真实 LIO-SAM 基线）逐项更新为实测结论。
