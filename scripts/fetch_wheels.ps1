#Requires -Version 5.1
<#
.SYNOPSIS
在 Windows 上下载 EDA1 训练所需的 Linux wheel（EDA1 无法访问外网）。

.DESCRIPTION
EDA1 的实测环境：Linux x86_64 / glibc 2.35 / CPython 3.10.12 / 4x RTX 4090。
本脚本在 Windows 上用 pip 的交叉下载能力抓 cp310 + manylinux 的 wheel，
把生成的目录上传到 EDA1 的 /home/lixinwen/MS-HTO/wheels/ 即可离线安装（加 -Zip 可额外打包）。

.EXAMPLE
powershell -ExecutionPolicy Bypass -File .\scripts\fetch_wheels.ps1

.EXAMPLE
powershell -ExecutionPolicy Bypass -File .\scripts\fetch_wheels.ps1 -TorchBuild cpu
#>
[CmdletBinding()]
param(
    [string]$OutDir = "$env:USERPROFILE\Downloads\ms_hto_wheels",
    # 可选值: cu124 / cu121 / cu126 / cu118 / cpu（对应 download.pytorch.org/whl 下的目录名）
    [string]$TorchBuild = "cu124",
    [string]$TorchVersion = "2.5.1",
    [string]$PythonVersion = "3.10",
    [switch]$Zip,
    [string[]]$Platform = @(
        "manylinux1_x86_64",
        "manylinux2014_x86_64",
        "manylinux_2_17_x86_64",
        "manylinux_2_28_x86_64"
    )
)

$ErrorActionPreference = "Stop"

Write-Host "== pip ==" -ForegroundColor Cyan
python -m pip --version
if ($LASTEXITCODE -ne 0) { throw "python/pip 不可用，请先安装 Python 3.x 并加入 PATH" }

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
Write-Host "输出目录: $OutDir" -ForegroundColor Cyan

# 交叉下载参数：只允许二进制 wheel，目标解释器 cp310，目标平台 manylinux。
$target = @(
    "--only-binary=:all:",
    "--python-version", $PythonVersion,
    "--implementation", "cp",
    "-d", $OutDir
)
foreach ($p in $Platform) { $target += @("--platform", $p) }

function Invoke-PipDownload {
    param([string[]]$Arguments)
    Write-Host "`n>> python -m pip download $($Arguments -join ' ')" -ForegroundColor DarkGray
    python -m pip download @Arguments
    if ($LASTEXITCODE -ne 0) { throw "pip download 失败: $($Arguments -join ' ')" }
}

# 1) 构建工具：EDA1 系统自带 setuptools 只有 59.6.0，不认 pyproject 的 src 布局，必须一起升级。
Invoke-PipDownload (@("pip", "setuptools", "wheel") + $target)

# 2) torch 及其 CUDA 运行时依赖（版本带本地标签，例如 2.5.1+cu124）。
$torchSpec = "torch==$TorchVersion+$TorchBuild"
Invoke-PipDownload (@(
    $torchSpec,
    "--index-url", "https://download.pytorch.org/whl/$TorchBuild",
    "--extra-index-url", "https://pypi.org/simple"
) + $target)

# 3) 其余运行/测试依赖（numpy、h5py、pytest 及 pytest 的传递依赖）。
Invoke-PipDownload (@("numpy==1.26.4", "h5py==3.11.0", "pytest==8.3.3") + $target)

# 4) 汇总
$files = Get-ChildItem -Path $OutDir -Filter *.whl
$totalMB = [math]::Round((($files | Measure-Object -Property Length -Sum).Sum / 1MB), 1)
Write-Host "`n共 $($files.Count) 个 wheel，合计 $totalMB MB" -ForegroundColor Green
$files | Sort-Object Name | ForEach-Object { Write-Host ("  {0}" -f $_.Name) }

$zipPath = "$OutDir.zip"
if ($Zip) {
    # 注意: Compress-Archive 对单个 >2GB 文件不可靠，wheel 较大时建议直接用 scp -r 传目录。
    if (Test-Path $zipPath) { Remove-Item $zipPath -Force }
    Compress-Archive -Path "$OutDir\*" -DestinationPath $zipPath
    Write-Host "`n已打包: $zipPath" -ForegroundColor Green
}

Write-Host @"

下一步（任选其一，wheel 总量约 3 GB）：
 A. PowerShell 直传目录（推荐，不需要打包）:
    scp -r "$OutDir" lixinwen@192.168.88.5:/home/lixinwen/MS-HTO/wheels/
 B. VS Code 资源管理器右键远程目录 MS-HTO/wheels -> Upload...，多选全部 .whl

到 EDA1 后执行：
    bash /home/lixinwen/MS-HTO/scripts/install_offline.sh
"@ -ForegroundColor Cyan
