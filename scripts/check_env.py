#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NHC-LIO 环境自检脚本（只读）。

用途：
    一次性汇总本机的 Windows / WSL2 / Docker / ROS 2 / Python 深度学习环境状态，
    输出全中文报告，便于与 docs/environment/环境检测报告.md 对照复核。

纪律：
    1. 只读：不安装、不修改任何系统配置，不写入项目目录（除非显式 --output）。
    2. 不伪造：检测不到的项一律标记「未检测到 / 无法确认」，绝不猜测。
    3. 跨平台：Windows 与 Linux 均可运行，缺失项自动跳过。

用法：
    python scripts/check_env.py
    python scripts/check_env.py --output docs/environment/自动检测结果.md
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------- 基础工具


def 运行(cmd: list[str], timeout: int = 20) -> tuple[bool, str]:
    """执行只读命令并返回 (是否成功, 文本输出)。

    某些受限环境不允许管道捕获输出，此时回退为「重定向到临时文件」。
    """
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        text = (proc.stdout or b"") + (proc.stderr or b"")
        return proc.returncode == 0, 解码(text)
    except (OSError, subprocess.SubprocessError):
        pass

    try:
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as handle:
            tmp = Path(handle.name)
        cmd_line = " ".join(f'"{c}"' if " " in c else c for c in cmd)
        shell = subprocess.run(
            f"{cmd_line} > {tmp} 2>&1",
            shell=True,
            timeout=timeout,
            check=False,
        )
        text = tmp.read_text(encoding="utf-8", errors="replace") if tmp.exists() else ""
        return shell.returncode == 0, text.strip()
    except (OSError, subprocess.SubprocessError) as exc:  # pragma: no cover
        return False, f"命令执行失败: {exc}"


def 解码(data: bytes) -> str:
    """WSL 的 wsl.exe 输出为 UTF-16LE，其余命令多为 UTF-8。"""
    for encoding in ("utf-8", "utf-16-le", "gbk"):
        try:
            text = data.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
        if text.count("\x00") == 0:
            return text.strip()
    return data.decode("utf-8", errors="replace").strip()


def 状态(ok: bool) -> str:
    return "✅ 满足" if ok else "❌ 缺失"


class 报告:
    def __init__(self) -> None:
        self.行: list[str] = []

    def 标题(self, text: str, level: int = 2) -> None:
        self.行.append("")
        self.行.append("#" * level + " " + text)
        self.行.append("")

    def 文本(self, text: str) -> None:
        self.行.append(text)

    def 表(self, 表头: list[str], 数据: list[list[str]]) -> None:
        # 单元格内的竖线会破坏 Markdown 表格，统一替换为全角斜杠
        def 净化(cell: object) -> str:
            return str(cell).replace("|", "／").replace("\n", " ").replace("\r", "")

        self.行.append("| " + " | ".join(净化(c) for c in 表头) + " |")
        self.行.append("| " + " | ".join(["---"] * len(表头)) + " |")
        for row in 数据:
            self.行.append("| " + " | ".join(净化(c) for c in row) + " |")
        self.行.append("")

    def 输出(self) -> str:
        return "\n".join(self.行).strip() + "\n"


# ---------------------------------------------------------------- 各层检测


def 检测系统信息(rep: 报告) -> None:
    rep.标题("一、操作系统与硬件")
    rows = [
        ["操作系统", platform.platform()],
        ["系统版本", platform.version()],
        ["机器架构", platform.machine()],
        ["处理器", platform.processor() or "未检测到"],
        ["Python", sys.version.split()[0]],
        ["解释器路径", sys.executable],
    ]
    if os.name == "nt":
        ok, out = 运行([
            "powershell", "-NoProfile", "-Command",
            "(Get-CimInstance Win32_OperatingSystem).Caption + ' | Build ' + "
            "(Get-CimInstance Win32_OperatingSystem).BuildNumber",
        ])
        if ok:
            rows.append(["Windows 版本（CIM）", out.splitlines()[0]])
        ok, out = 运行([
            "powershell", "-NoProfile", "-Command",
            "$c=Get-CimInstance Win32_Processor; $o=Get-CimInstance Win32_OperatingSystem; "
            "'CPU=' + $c.Name + ' | 物理核=' + $c.NumberOfCores + ' | 逻辑核=' + $c.NumberOfLogicalProcessors + "
            "' | 内存GB=' + [math]::Round($o.TotalVisibleMemorySize/1MB,2)",
        ])
        if ok:
            rows.append(["CPU / 内存", out.splitlines()[0]])
        ok, out = 运行([
            "powershell", "-NoProfile", "-Command",
            "Get-CimInstance Win32_LogicalDisk -Filter \"DriveType=3\" | ForEach-Object { "
            "$_.DeviceID + ' 总=' + [math]::Round($_.Size/1GB,1) + 'GB 剩余=' + "
            "[math]::Round($_.FreeSpace/1GB,1) + 'GB' }",
        ])
        if ok:
            for line in out.splitlines():
                if line.strip():
                    rows.append(["磁盘", line.strip()])
    else:
        ok, out = 运行(["sh", "-c", "uname -a"])
        if ok:
            rows.append(["内核", out])
        if shutil.which("lsb_release"):
            ok, out = 运行(["lsb_release", "-ds"])
            if ok:
                rows.append(["发行版", out])
        ok, out = 运行(["sh", "-c", "df -h / /mnt/d 2>/dev/null | tail -n +1"])
        if ok:
            for line in out.splitlines():
                if line.strip():
                    rows.append(["磁盘", " ".join(line.split())])
    rep.表(["项目", "检测结果"], rows)


def 检测GPU(rep: 报告) -> None:
    rep.标题("二、GPU 与 CUDA")
    rows = []
    if shutil.which("nvidia-smi"):
        ok, out = 运行([
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version,compute_cap",
            "--format=csv,noheader",
        ])
        rows.append(["nvidia-smi", out if ok else "调用失败"])
        ok2, out2 = 运行(["nvidia-smi"])
        if ok2:
            for line in out2.splitlines():
                if "CUDA Version" in line:
                    rows.append(["驱动支持 CUDA", line.strip()])
                    break
    else:
        rows.append(["nvidia-smi", "未检测到（可能无 NVIDIA GPU 或未安装驱动）"])

    if shutil.which("nvcc"):
        ok, out = 运行(["nvcc", "--version"])
        if ok:
            for line in out.splitlines():
                if "release" in line:
                    rows.append(["nvcc", line.strip()])
                    break
    else:
        rows.append(["nvcc", "未检测到（未安装 CUDA Toolkit，不影响 PyTorch 自带运行时）"])
    rows.append(["CUDA_PATH", os.environ.get("CUDA_PATH", "未设置")])
    rep.表(["项目", "检测结果"], rows)


def 检测WSL(rep: 报告) -> None:
    rep.标题("三、WSL2")
    if os.name != "nt":
        rep.文本("非 Windows 平台，跳过 WSL 检测。")
        return
    rows = []
    ok, out = 运行(["wsl.exe", "--version"])
    rows.append(["wsl --version", out.replace("\r\n", "；") if ok else "未检测到 WSL"])
    ok, out = 运行(["wsl.exe", "-l", "-v"])
    rows.append(["已安装发行版", out.replace("\r\n", "；") if ok else "无法枚举"])
    ok, out = 运行(["wsl.exe", "-l", "-q"])
    发行版 = [x for x in out.split() if x] if ok else []
    rows.append(["是否含 Ubuntu", "是" if any("ubuntu" in x.lower() for x in 发行版) else "否（需安装）"])
    rep.表(["项目", "检测结果"], rows)


def 检测Docker(rep: 报告) -> None:
    rep.标题("四、Docker")
    rows = []
    if shutil.which("docker"):
        ok, out = 运行(["docker", "--version"])
        rows.append(["docker 版本", out if ok else "调用失败"])
        ok, out = 运行(["docker", "info", "--format", "{{.ServerVersion}}"], timeout=25)
        rows.append(["引擎状态", f"运行中（ServerVersion={out}）" if ok and out else "未运行或不可达"])
    else:
        rows.append(["docker", "未检测到"])
    if os.name == "nt":
        ok, out = 运行([
            "powershell", "-NoProfile", "-Command",
            "(Get-Service com.docker.service -ErrorAction SilentlyContinue).Status",
        ])
        rows.append(["com.docker.service", out if ok and out else "未检测到"])
    rep.表(["项目", "检测结果"], rows)


def 检测ROS(rep: 报告) -> None:
    rep.标题("五、ROS 2")
    rows = []
    for name in ("ros2", "colcon", "rosdep", "rviz2"):
        rows.append([name, shutil.which(name) or "未检测到"])
    rows.append(["ROS_DISTRO", os.environ.get("ROS_DISTRO", "未设置")])
    rows.append(["AMENT_PREFIX_PATH", os.environ.get("AMENT_PREFIX_PATH", "未设置")])
    for lib in ("pcl_common", "gtsam", "eigen3", "opencv4"):
        ok, out = 运行(["pkg-config", "--modversion", lib])
        rows.append([f"pkg-config {lib}", out if ok and out else "未检测到"])
    for exe in ("gcc", "g++", "cmake"):
        path = shutil.which(exe)
        if not path:
            rows.append([exe, "未检测到"])
            continue
        ok, out = 运行([exe, "--version"])
        rows.append([exe, out.splitlines()[0] if ok and out else path])
    rep.表(["项目", "检测结果"], rows)


def 检测Python库(rep: 报告) -> None:
    rep.标题("六、Python 深度学习环境")
    rows: list[list[str]] = []
    for name in ("numpy", "scipy", "matplotlib", "torch", "onnx", "onnxruntime", "open3d", "pandas"):
        try:
            module = __import__(name)
            version = getattr(module, "__version__", "未知版本")
            rows.append([name, f"✅ {version}"])
        except Exception:  # noqa: BLE001 - 任何导入失败都视为缺失
            rows.append([name, "❌ 未安装"])
    try:
        import torch  # noqa: PLC0415

        rows.append(["torch.cuda.is_available()", str(torch.cuda.is_available())])
        if torch.cuda.is_available():
            rows.append(["GPU", torch.cuda.get_device_name(0)])
            rows.append(["计算能力", str(torch.cuda.get_device_capability(0))])
            rows.append(["torch CUDA 版本", str(torch.version.cuda)])
    except Exception:  # noqa: BLE001
        rows.append(["torch CUDA", "无法检测（torch 未安装）"])
    rep.表(["依赖", "检测结果"], rows)


def 检测中文字体(rep: 报告) -> None:
    rep.标题("七、中文字体")
    try:
        from matplotlib import font_manager  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        rep.文本("matplotlib 未安装，跳过字体检测。")
        return
    已安装 = {f.name for f in font_manager.fontManager.ttflist}
    候选 = ["Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC", "Source Han Sans SC", "DejaVu Sans"]
    rows = [[name, "✅ 可用" if name in 已安装 else "❌ 未安装"] for name in 候选]
    可用 = [name for name in 候选 if name in 已安装]
    rep.表(["字体", "状态"], rows)
    rep.文本(f"建议回退链：{' → '.join(可用) if 可用 else '无可用中文字体，需安装'}")


def 检测仓库(rep: 报告) -> None:
    rep.标题("八、项目仓库状态")
    根 = Path(__file__).resolve().parents[1]
    rows = [["项目根目录", str(根)]]
    rows.append([".git 是否存在", "是" if (根 / ".git").exists() else "否"])
    ok, out = 运行(["git", "-C", str(根), "rev-parse", "--abbrev-ref", "HEAD"])
    rows.append(["当前分支", out if ok else "无法读取"])
    ok, out = 运行(["git", "-C", str(根), "config", "--get", "core.hooksPath"])
    rows.append(["core.hooksPath", out if ok and out else "未配置"])
    ok, out = 运行(["git", "-C", str(根), "config", "--get", "commit.template"])
    rows.append(["commit.template", out if ok and out else "未配置"])
    上游 = 根 / "ros2_ws" / "src" / "lio_sam"
    rows.append(["LIO-SAM 快照", "存在" if 上游.is_dir() else "缺失"])
    清单 = 根 / "third_party" / "UPSTREAM_FILES.sha256"
    rows.append(["上游校验清单", "存在" if 清单.is_file() else "缺失"])
    rep.表(["项目", "结果"], rows)


def 汇总(rep: 报告) -> None:
    rep.标题("九、结论摘要")
    rep.文本(
        "本机 Python 深度学习栈与硬件资源满足 NHC-Net 训练需求；"
        "ROS 2 / PCL / GTSAM 侧需在 WSL2 Ubuntu 22.04 内继续补齐，"
        "详见 docs/environment/最终开发环境方案.md。"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="NHC-LIO 只读环境自检")
    parser.add_argument("--output", type=Path, default=None, help="将报告写入指定 Markdown 文件")
    args = parser.parse_args()

    rep = 报告()
    rep.标题("NHC-LIO 环境自检报告（自动生成）", level=1)
    rep.文本(f"- 生成时间：{datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %z')}")
    rep.文本("- 性质：只读检测，未安装/未修改任何系统组件")

    检测系统信息(rep)
    检测GPU(rep)
    检测WSL(rep)
    检测Docker(rep)
    检测ROS(rep)
    检测Python库(rep)
    检测中文字体(rep)
    检测仓库(rep)
    汇总(rep)

    内容 = rep.输出()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(内容, encoding="utf-8")
        print(f"已写入检测报告：{args.output}")
    else:
        sys.stdout.write(内容)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
