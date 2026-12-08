#!/usr/bin/env bash
# =============================================================================
# NHC-LIO 复现工程：ROS 2 Humble 环境安装脚本（在 WSL2 Ubuntu 22.04 内运行）
#
# 用法：
#   bash environment/ros2/install_ros2_humble.sh                 # 官方源
#   bash environment/ros2/install_ros2_humble.sh --mirror ustc   # 国内镜像（可选）
#   bash environment/ros2/install_ros2_humble.sh --skip-gtsam    # 跳过 GTSAM（已装）
#
# 说明：
#   1. 脚本只安装**项目所需**的软件包，不修改系统驱动、不改内核；
#   2. 全程可重复执行（已安装的包会被 apt 跳过）；
#   3. 预计下载 2~4 GB、磁盘占用 8~12 GB、耗时 20~60 分钟（取决于网络）；
#   4. 若公司网络限制 GitHub / packages.ros.org，请改用 --mirror 或先配置代理。
# =============================================================================
set -euo pipefail

镜像="none"
安装GTSAM=1
安装桌面版=1
ROS版本="humble"
发行代号="jammy"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mirror) 镜像="${2:-none}"; shift 2 ;;
    --skip-gtsam) 安装GTSAM=0; shift ;;
    --skip-desktop) 安装桌面版=0; shift ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "未知参数：$1" >&2; exit 2 ;;
  esac
done

信息() { printf '\033[1;34m[信息]\033[0m %s\n' "$*"; }
成功() { printf '\033[1;32m[成功]\033[0m %s\n' "$*"; }
警告() { printf '\033[1;33m[警告]\033[0m %s\n' "$*"; }
失败() { printf '\033[1;31m[失败]\033[0m %s\n' "$*" >&2; exit 1; }

# ---------------- 0. 前置检查 ----------------
[[ -f /etc/os-release ]] || 失败 "无法识别系统（缺少 /etc/os-release）"
# shellcheck disable=SC1091
. /etc/os-release
[[ "${VERSION_CODENAME:-}" == "$发行代号" ]] || 失败 "本脚本要求 Ubuntu 22.04（jammy），当前为 ${PRETTY_NAME:-未知}"

信息 "系统：${PRETTY_NAME}（${VERSION_CODENAME}）"
command -v sudo >/dev/null || 失败 "缺少 sudo"
sudo -v || 失败 "sudo 鉴权失败，请确认当前用户在 sudo 组"

可用空间_GB=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
(( 可用空间_GB >= 12 )) || 警告 "根分区可用 ${可用空间_GB} GB，建议 ≥12 GB"

# ---------------- 1. 基础工具与可选镜像 ----------------
信息 "安装基础工具（curl/gnupg/lsb-release/软件源管理）"
sudo apt-get update -y
sudo apt-get install -y curl gnupg lsb-release software-properties-common ca-certificates

case "$镜像" in
  ustc)
    信息 "启用中科大 Ubuntu 镜像（仅替换系统源，不改 ROS 源）"
    sudo sed -i 's@//.*archive.ubuntu.com@//mirrors.ustc.edu.cn@g; s@//security.ubuntu.com@//mirrors.ustc.edu.cn@g' /etc/apt/sources.list
    sudo apt-get update -y
    ;;
  tuna)
    信息 "启用清华 Ubuntu 镜像"
    sudo sed -i 's@//.*archive.ubuntu.com@//mirrors.tuna.tsinghua.edu.cn@g; s@//security.ubuntu.com@//mirrors.tuna.tsinghua.edu.cn@g' /etc/apt/sources.list
    sudo apt-get update -y
    ;;
  none) ;;
  *) 警告 "未知镜像选项 $镜像，忽略" ;;
esac

# ---------------- 2. 添加 ROS 2 apt 源 ----------------
if [[ ! -f /etc/apt/sources.list.d/ros2.list && ! -f /etc/apt/sources.list.d/ros2.sources ]]; then
  信息 "添加 ROS 2 apt 源（优先官方 ros2-apt-source，失败回退经典 key 方式）"
  if ROS_APT_SOURCE_VERSION=$(curl -fsSL https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
        | grep -F '"tag_name"' | awk -F'"' '{print $4}') && [[ -n "${ROS_APT_SOURCE_VERSION}" ]]; then
    curl -fsSL -o /tmp/ros2-apt-source.deb \
      "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.${发行代号}_all.deb" \
      && sudo dpkg -i /tmp/ros2-apt-source.deb
  else
    警告 "GitHub 不可达，改用经典 key 方式"
    sudo curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
      -o /usr/share/keyrings/ros-archive-keyring.gpg
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu ${发行代号} main" \
      | sudo tee /etc/apt/sources.list.d/ros2.list >/dev/null
  fi
  sudo apt-get update -y
else
  信息 "已存在 ROS 2 apt 源，跳过"
fi

# ---------------- 3. 安装 ROS 2 Humble ----------------
if [[ $安装桌面版 -eq 1 ]]; then
  信息 "安装 ros-${ROS版本}-desktop（含 RViz2、rclcpp、tf2 等，约 1.5 GB）"
  sudo apt-get install -y "ros-${ROS版本}-desktop"
fi
信息 "安装 ros-dev-tools（colcon、rosdep 等）"
sudo apt-get install -y ros-dev-tools

# ---------------- 4. LIO-SAM 依赖 ----------------
信息 "安装 LIO-SAM 依赖（PCL / OpenCV / xacro / nav2 / robot_localization 等）"
sudo apt-get install -y \
  "ros-${ROS版本}-perception-pcl" \
  "ros-${ROS版本}-pcl-msgs" \
  "ros-${ROS版本}-vision-opencv" \
  "ros-${ROS版本}-xacro" \
  "ros-${ROS版本}-navigation2" \
  "ros-${ROS版本}-robot-localization" \
  "ros-${ROS版本}-robot-state-publisher" \
  "ros-${ROS版本}-tf2-sensor-msgs" \
  "ros-${ROS版本}-tf2-geometry-msgs" \
  libpcl-dev libeigen3-dev libopencv-dev

# ---------------- 5. GTSAM 4.1（上游 Dockerfile 同款 PPA） ----------------
if [[ $安装GTSAM -eq 1 ]]; then
  信息 "安装 GTSAM 4.1（ppa:borglab/gtsam-release-4.1）"
  if sudo add-apt-repository -y ppa:borglab/gtsam-release-4.1; then
    sudo apt-get update -y
    sudo apt-get install -y libgtsam-dev libgtsam-unstable-dev || 警告 "GTSAM 安装失败，可改用源码编译（见安装手册 §5）"
  else
    警告 "PPA 不可用（网络或签名问题），请按安装手册 §5 源码编译 GTSAM 4.1.1"
  fi
fi

# ---------------- 6. 中文字体（WSLg 下 RViz2/图表中文） ----------------
信息 "安装中文字体 fonts-noto-cjk"
sudo apt-get install -y fonts-noto-cjk

# ---------------- 7. 环境加载 ----------------
信息 "写入 ~/.bashrc：source ROS 2 环境"
if ! grep -q "source /opt/ros/${ROS版本}/setup.bash" ~/.bashrc 2>/dev/null; then
  printf '\n# ROS 2 %s\nsource /opt/ros/%s/setup.bash\n' "$ROS版本" "$ROS版本" >> ~/.bashrc
fi
# shellcheck disable=SC1091
source "/opt/ros/${ROS版本}/setup.bash"

# ---------------- 8. 自检 ----------------
信息 "执行自检"
bash "$(dirname "$0")/verify_environment.sh" || 警告 "自检未全部通过，请查看上面输出"

成功 "安装流程结束。新开终端或执行：source /opt/ros/${ROS版本}/setup.bash"
信息 "下一步：cd /mnt/d/APP/Graduate/CY/ros2_ws && colcon build --symlink-install"
