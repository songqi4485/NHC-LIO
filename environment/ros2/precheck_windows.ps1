# =============================================================================
# NHC-LIO：工位电脑「无需代码」预检脚本（只读，可单独复制到任意 Windows 机器运行）
#
# 用法（PowerShell 5.1 或 7 均可）：
#   powershell -ExecutionPolicy Bypass -File precheck_windows.ps1
#
# 作用：在把工程拷贝到工位电脑之前，先确认硬件/系统/WSL/网络/权限是否满足。
# 脚本不安装、不修改任何东西（只读查询）。
# =============================================================================

$ErrorActionPreference = 'SilentlyContinue'

function Row($name, $value, $verdict) {
    '{0,-24} {1,-50} {2}' -f $name, $value, $verdict
}

Write-Host "=============================================================="
Write-Host "NHC-LIO 工位电脑预检（只读）"
Write-Host "=============================================================="
Row "检查项" "实测值" "判定"
Row "------------------------" "--------------------------------------------------" "------"

# ---------------- 1. 系统与硬件 ----------------
$os = Get-CimInstance Win32_OperatingSystem
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$build = 0
[void][int]::TryParse(($os.BuildNumber -as [string]), [ref]$build)
Row "Windows 版本" "$($os.Caption) / $($os.Version) / build $($os.BuildNumber)" $(if ($build -ge 22000) { "OK" } else { "WARN: need Win11" })
Row "CPU" "$($cpu.Name), $($cpu.NumberOfCores)C/$($cpu.NumberOfLogicalProcessors)T" "OK"

$memGB = [math]::Round($os.TotalVisibleMemorySize / 1MB, 1)
$freeGB = [math]::Round($os.FreePhysicalMemory / 1MB, 1)
Row "内存(GB)" "$memGB (free $freeGB)" $(if ($memGB -ge 16) { "OK" } else { "WARN: <16GB" })

$gpu = Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'NVIDIA' } | Select-Object -First 1
if ($gpu) {
    $smi = (nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>$null) -join '; '
    if (-not $smi) { $smi = "$($gpu.Name) (driver $($gpu.DriverVersion))" }
    Row "NVIDIA GPU" $smi "OK"
} else {
    Row "NVIDIA GPU" "not found" "WARN: CPU only"
}

foreach ($d in (Get-PSDrive -PSProvider FileSystem | Where-Object { $_.Name -eq 'C' -or $_.Name -eq 'D' })) {
    $free = [math]::Round($d.Free / 1GB, 1)
    Row "磁盘 $($d.Name) 可用(GB)" "$free" $(if ($free -ge 15) { "OK" } else { "WARN: need >=15GB" })
}

# ---------------- 2. 管理员权限与虚拟化 ----------------
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
Row "当前是否管理员" $(if ($isAdmin) { "yes" } else { "no" }) $(if ($isAdmin) { "OK" } else { "WARN: wsl install needs admin" })

$vm = Get-CimInstance Win32_OptionalFeature -Filter "Name='VirtualMachinePlatform'" | Select-Object -First 1
$vmState = if ($vm) { $vm.InstallState } else { "unknown" }
Row "虚拟机平台组件" "$vmState" $(if ($vmState -eq 1) { "OK" } else { "CHECK: enable it" })

# ---------------- 3. WSL ----------------
$wslText = ((wsl.exe --version 2>&1 | Out-String) -replace "`0", "")
if ($wslText -match 'WSL') {
    $firstLine = ($wslText -split "`r?`n" | Where-Object { $_ -match 'WSL' } | Select-Object -First 1)
    Row "WSL 版本" $firstLine.Trim() "OK"
    $distrosRaw = ((wsl.exe -l -q 2>&1 | Out-String) -replace "`0", "")
    $distros = ($distrosRaw -split "`r?`n" | Where-Object { $_.Trim() }) -join ', '
    Row "已装发行版" $(if ($distros) { $distros } else { "none" }) $(if ($distros -match 'Ubuntu') { "OK" } else { "MISSING: no Ubuntu" })
} else {
    Row "WSL" "not installed or not usable" "MISSING"
}

# ---------------- 4. 工具链 ----------------
$git = (git --version 2>$null) -join ''
Row "Git" $(if ($git) { $git } else { "not found" }) $(if ($git) { "OK" } else { "WARN" })
$py = ((python --version 2>&1) -join '')
Row "Python" $(if ($py) { $py } else { "not found" }) $(if ($py) { "OK" } else { "WARN" })
$cm = ((cmake --version 2>$null) | Select-Object -First 1)
Row "CMake" $(if ($cm) { $cm } else { "not found" }) $(if ($cm) { "OK" } else { "WARN (WSL side needed)" })

# ---------------- 5. Docker（可选，方案 B 才需要） ----------------
$docker = (docker --version 2>$null) -join ''
Row "Docker" $(if ($docker) { $docker } else { "not installed (optional)" }) $(if ($docker) { "OK" } else { "-" })

# ---------------- 6. 网络可达性（决定能否直接 apt/pip） ----------------
Row "网络目标" "结果" "判定"
foreach ($target in @('packages.ros.org', 'github.com', 'pypi.org', 'download.pytorch.org', 'registry-1.docker.io')) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $ok = Test-NetConnection -ComputerName $target -Port 443 -InformationLevel Quiet -WarningAction SilentlyContinue
    $sw.Stop()
    Row "  $target" $(if ($ok) { "reachable, $($sw.ElapsedMilliseconds) ms" } else { "unreachable" }) $(if ($ok) { "OK" } else { "MISSING: need proxy/mirror" })
}
Row "代理环境变量" "HTTP_PROXY=$($env:HTTP_PROXY); HTTPS_PROXY=$($env:HTTPS_PROXY)" "-"

# ---------------- 7. 中文字体 ----------------
$fonts = Get-ChildItem C:\Windows\Fonts | Where-Object { $_.Name -match '^(msyh|simhei|simsun)' } | Select-Object -ExpandProperty Name
Row "中文字体" (($fonts | Select-Object -First 3) -join ', ') $(if ($fonts) { "OK" } else { "MISSING" })

Write-Host "--------------------------------------------------------------"
Write-Host "本脚本只读。可提前下载的内容见 docs/environment/提前下载清单.md"
Write-Host "=============================================================="
