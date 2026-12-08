# =============================================================================
# NHC-LIO：Windows 侧 Python 依赖「离线轮子」预下载脚本
#
# 用法（在工位电脑上，无需工程代码）：
#   powershell -ExecutionPolicy Bypass -File download_wheels.ps1 -OutDir D:\wheelhouse
#   powershell -ExecutionPolicy Bypass -File download_wheels.ps1 -OutDir D:\wheelhouse -Cpu
#
# 说明：
#   - 只下载 .whl（不安装），生成可离线 pip install --no-index --find-links 的目录；
#   - torch 默认走 cu124 官方源（Windows 轮子约 2.4~2.6 GB），-Cpu 则下 CPU 版；
#   - 版本号与工程一致；若已有更新版本，请先确认兼容再改。
# =============================================================================

param(
    [string]$OutDir = "D:\wheelhouse",
    [string]$Python = "python",
    [switch]$Cpu,
    [switch]$SkipTorch,
    [switch]$SkipOpen3d
)

$ErrorActionPreference = 'Stop'

Write-Host "Python: $((& $Python --version 2>&1) -join '')"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
Write-Host "输出目录: $OutDir"

$packages = @(
    "numpy>=2.0",
    "scipy>=1.13",
    "matplotlib>=3.8",
    "pandas>=2.2",
    "pillow>=10",
    "PyYAML>=6",
    "tqdm>=4.66",
    "scikit-learn>=1.4",
    "pytest>=8",
    "onnx>=1.16",
    "onnxruntime-gpu>=1.18"
)

if (-not $SkipTorch) {
    $torchIndex = if ($Cpu) { "https://download.pytorch.org/whl/cpu" } else { "https://download.pytorch.org/whl/cu124" }
    Write-Host "下载 torch（源：$torchIndex，体积较大）"
    & $Python -m pip download torch torchvision --index-url $torchIndex --dest $OutDir
}

Write-Host "下载通用依赖"
& $Python -m pip download @packages --dest $OutDir

if (-not $SkipOpen3d) {
    Write-Host "下载 open3d（可选，点云可视化）"
    try {
        & $Python -m pip download open3d --dest $OutDir
    } catch {
        Write-Warning "open3d 下载失败（可能无匹配轮子），可稍后在线安装。"
    }
}

$stat = Get-ChildItem $OutDir -File | Measure-Object Length -Sum
Write-Host "--------------------------------------------------------------"
Write-Host ("完成：{0} 个文件，合计 {1:N2} GB" -f $stat.Count, ($stat.Sum / 1GB))
Write-Host "离线安装（工程侧，按需裁剪包名）："
Write-Host "  $Python -m pip install --no-index --find-links `"$OutDir`" numpy scipy matplotlib pandas pillow PyYAML tqdm scikit-learn pytest onnx onnxruntime-gpu torch torchvision"
