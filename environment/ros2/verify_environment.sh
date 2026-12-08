#!/usr/bin/env bash
# =============================================================================
# NHC-LIO 复现工程：ROS 2 / C++ 依赖自检脚本（在 WSL2 Ubuntu 22.04 内运行）
#
# 用法：bash environment/ros2/verify_environment.sh
# 退出码：0 = 关键项全部通过；1 = 存在缺失（详见输出）
# =============================================================================
set -uo pipefail

通过=0
失败=0
跳过=0

检查() {
  local 名称="$1"; shift
  if "$@" >/dev/null 2>&1; then
    printf '\033[1;32m[✅]\033[0m %-34s %s\n' "$名称" "通过"
    通过=$((通过 + 1))
  else
    printf '\033[1;31m[❌]\033[0m %-34s %s\n' "$名称" "缺失"
    失败=$((失败 + 1))
  fi
}

版本() {
  local 名称="$1"; shift
  local 输出
  if 输出=$("$@" 2>&1 | head -n 1); then
    printf '\033[1;32m[✅]\033[0m %-34s %s\n' "$名称" "${输出:0:60}"
    通过=$((通过 + 1))
  else
    printf '\033[1;31m[❌]\033[0m %-34s %s\n' "$名称" "缺失"
    失败=$((失败 + 1))
  fi
}

echo "=============================================================="
echo "NHC-LIO 环境自检（ROS 2 / C++）"
echo "=============================================================="
echo "系统：$(. /etc/os-release 2>/dev/null && echo "${PRETTY_NAME:-未知}")"
echo "WSL 内核：$(uname -r)"
echo "--------------------------------------------------------------"

版本 "CMake"            cmake --version
版本 "GCC"              gcc --version
版本 "G++"              g++ --version
检查 "colcon"           bash -lc "source /opt/ros/humble/setup.bash && command -v colcon"
检查 "ros2 命令"        bash -lc "source /opt/ros/humble/setup.bash && command -v ros2"
版本 "rviz2（桌面版含）" bash -lc "source /opt/ros/humble/setup.bash && rviz2 --help"
检查 "pkg-config gtsam" pkg-config --exists gtsam
检查 "pkg-config pcl_common" pkg-config --exists pcl_common
检查 "pkg-config eigen3" pkg-config --exists eigen3
检查 "pkg-config opencv4" pkg-config --exists opencv4
检查 "ROS 包 rosidl 生成器" bash -lc "source /opt/ros/humble/setup.bash && ros2 pkg prefix rosidl_default_generators"
检查 "ROS 包 pcl_conversions" bash -lc "source /opt/ros/humble/setup.bash && ros2 pkg prefix pcl_conversions"
检查 "中文环境（CJK 字体）" bash -lc "fc-list :lang=zh | head -n 1"
检查 "GPU（nvidia-smi）"  bash -lc "nvidia-smi -L"

echo "--------------------------------------------------------------"
if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists gtsam; then
  echo "GTSAM 版本：$(pkg-config --modversion gtsam)"
fi
if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists pcl_common; then
  echo "PCL   版本：$(pkg-config --modversion pcl_common)"
fi
echo "--------------------------------------------------------------"
printf '汇总：通过 %d 项，缺失 %d 项\n' "$通过" "$失败"
if (( 失败 > 0 )); then
  echo "提示：缺失项请参考 docs/environment/ROS2环境安装手册.md 对应小节补齐。"
  exit 1
fi
echo "全部关键项通过，可执行：cd ros2_ws && colcon build --symlink-install"
exit 0
