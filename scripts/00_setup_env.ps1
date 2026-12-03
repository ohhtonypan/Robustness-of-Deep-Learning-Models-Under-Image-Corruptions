<#
.SYNOPSIS
    T1 环境固化：创建虚拟环境 → 安装 CUDA 版 PyTorch → 安装其余依赖 → 重定向缓存。

.DESCRIPTION
    本脚本解决 ENVIRONMENT_REPORT.md 中的四个问题：
      B1  torch 是 CPU-only 构建        -> 从 cu126 wheel 索引安装
      B2  matplotlib 与 numpy 2.x 不兼容 -> 在干净 venv 内安装彼此兼容的版本
      B3  系统级 Python 无虚拟环境        -> 建立仓库内 .venv
      B6  C 盘仅剩 12.9 GB               -> 所有第三方缓存重定向到 <repo>\.cache

    设计原则：
      * 幂等（可重复执行）：已有的 venv 不重建，pip 已满足的依赖不重装。
      * 不改动系统 Python，不修改用户级环境变量。所有副作用都限制在
        <repo>\.venv 与 <repo>\.cache 两个目录内，删掉它们即可完全回滚。
      * 任何一步失败立即抛错并给出可读原因，不做"假装成功"的处理。

.PARAMETER TorchIndex
    PyTorch wheel 索引地址。默认 SJTU 镜像（ENVIRONMENT_REPORT §4 实测可达）。
    备用：https://mirrors.nju.edu.cn/pytorch/whl/cu126

.PARAMETER PypiIndex
    普通 Python 包的索引。默认清华镜像。

.PARAMETER SkipTorch
    跳过 torch 安装（用于只修补其余依赖时）。

.PARAMETER SkipDeps
    跳过非 torch 依赖的安装。

.EXAMPLE
    pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\00_setup_env.ps1

.NOTES
    本文件必须保存为 UTF-8 with BOM。
    原因：Windows PowerShell 5.1 在没有 BOM 时会用系统 ANSI 代码页（中文系统为 GBK）
    解析 .ps1，中文注释被解码成乱码后会导致语法错误。用 VS Code 保存时请选 "UTF-8 with BOM"。

    注意本文件里同时存在两种相反的编码需求：
      * .ps1 自身        -> 必须带 BOM（否则 PS 5.1 解析失败）
      * 生成的 pip.ini   -> 必须无 BOM（Python 的 configparser 不剥离 BOM，
                            会把首行读成 "\\ufeff[global]" 而使 index-url 静默失效）
    两者不可统一，请勿"顺手"改成一致。
#>
[CmdletBinding()]
param(
    [string]$TorchIndex = "https://mirror.sjtu.edu.cn/pytorch-wheels/cu126",
    [string]$PypiIndex  = "https://pypi.tuna.tsinghua.edu.cn/simple",
    [switch]$SkipTorch,
    [switch]$SkipDeps
)

$ErrorActionPreference = "Stop"

# ---------------------------------------------------------------- 路径
$RepoRoot  = Split-Path -Parent $PSScriptRoot
$VenvDir   = Join-Path $RepoRoot ".venv"
$CacheRoot = Join-Path $RepoRoot ".cache"
$Py        = Join-Path $VenvDir "Scripts\python.exe"
$PipIni    = Join-Path $VenvDir "pip.ini"
$SitePkgs  = Join-Path $VenvDir "Lib\site-packages"

function Write-Step {
    param([string]$Tag, [string]$Message)
    Write-Host ""
    Write-Host ("=== [{0}] {1}" -f $Tag, $Message) -ForegroundColor Cyan
}

function Write-Ok {
    param([string]$Message)
    Write-Host ("    OK  {0}" -f $Message) -ForegroundColor Green
}

function Assert-LastExit {
    param([string]$What)
    if ($LASTEXITCODE -ne 0) {
        throw ("{0} 失败（exit code = {1}）。请查看上方 pip 输出。" -f $What, $LASTEXITCODE)
    }
}

# 以 UTF-8 无 BOM 写文件。
# 为什么必须这样：Windows PowerShell 5.1 的 `-Encoding utf8` 会写入 BOM，
# 而 pip.ini 由 Python 的 configparser 读取，BOM 会让首行变成 "\ufeff[global]"，
# 导致 index-url 静默失效 —— 这类问题极难排查，所以统一走 .NET 显式无 BOM。
function Write-TextFile {
    param([string]$Path, [string]$Content)
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($Path, $Content, $utf8NoBom)
}

Write-Host "仓库根目录 : $RepoRoot"
Write-Host "虚拟环境   : $VenvDir"
Write-Host "缓存目录   : $CacheRoot"
Write-Host "torch 索引 : $TorchIndex"
Write-Host "PyPI 索引  : $PypiIndex"

# ================================================================ 1. 基础解释器
Write-Step "1/7" "检查基础 Python"
$basePy = (Get-Command python -ErrorAction Stop).Source
$baseVer = & python --version 2>&1
Write-Ok ("{0}  ({1})" -f $baseVer, $basePy)

$baseInfo = & python -c "import sys; print('{0}.{1}'.format(*sys.version_info[:2]))"
if ($baseInfo -ne "3.12") {
    throw ("本项目按 Python 3.12 验证（wheel 标签 cp312），当前基础解释器是 {0}。请勿继续。" -f $baseInfo)
}
Write-Ok "版本 3.12 与 torch wheel 的 cp312 标签匹配"

# ================================================================ 2. 虚拟环境
Write-Step "2/7" "创建虚拟环境（已存在则跳过）"
if (Test-Path $Py) {
    Write-Ok "已存在，跳过创建"
} else {
    & python -m venv $VenvDir
    Assert-LastExit "python -m venv"
    Write-Ok "已创建 $VenvDir"
}
$venvVer = & $Py --version 2>&1
Write-Ok ("venv 解释器：{0}" -f $venvVer)

# ================================================================ 3. 缓存重定向
Write-Step "3/7" "重定向缓存到项目盘（解决 B6）"
foreach ($sub in @("pip", "matplotlib", "torch", "huggingface", "xdg")) {
    $d = Join-Path $CacheRoot $sub
    if (-not (Test-Path $d)) { New-Item -ItemType Directory -Path $d -Force | Out-Null }
}
Write-Ok "缓存子目录就绪：$CacheRoot"

# pip.ini：让这个 venv 里的 pip 永远用镜像 + 项目盘缓存
$pipIniContent = @"
[global]
index-url = $PypiIndex
cache-dir = $(Join-Path $CacheRoot 'pip')
disable-pip-version-check = true
timeout = 60
"@
Write-TextFile -Path $PipIni -Content $pipIniContent
Write-Ok "已写入 $PipIni"

# sitecustomize.py：让 matplotlib / torch 的缓存也落在项目盘
# （位于 venv 内，随 venv 一起删除，不影响系统 Python）
$siteCustomize = @"
# 由 scripts/00_setup_env.ps1 自动生成，请勿手工编辑。
# 作用：把第三方库的缓存目录重定向到仓库所在盘，避免写满 C 盘（ENVIRONMENT_REPORT B6）。
import os
from pathlib import Path

_CACHE = Path(r"$CacheRoot")

for _var, _sub in (
    ("MPLCONFIGDIR", "matplotlib"),
    ("TORCH_HOME", "torch"),
    ("HF_HOME", "huggingface"),
    ("XDG_CACHE_HOME", "xdg"),
):
    os.environ.setdefault(_var, str(_CACHE / _sub))
"@
Write-TextFile -Path (Join-Path $SitePkgs "sitecustomize.py") -Content $siteCustomize
Write-Ok "已写入 $SitePkgs\sitecustomize.py"

# 本进程内的 pip 也指向项目盘缓存
$env:PIP_CACHE_DIR = (Join-Path $CacheRoot "pip")
$env:MPLCONFIGDIR  = (Join-Path $CacheRoot "matplotlib")
$env:TORCH_HOME    = (Join-Path $CacheRoot "torch")

# ================================================================ 4. pip 升级
Write-Step "4/7" "升级 pip"
& $Py -m pip install --upgrade pip --index-url $PypiIndex --disable-pip-version-check
Assert-LastExit "pip 升级"
$pipVer = & $Py -m pip --version
Write-Ok $pipVer

# ================================================================ 5. torch (CUDA)
Write-Step "5/7" "安装 CUDA 版 PyTorch（这是最耗时的一步，约 2-4 GB）"
if ($SkipTorch) {
    Write-Host "    -- 按要求跳过（-SkipTorch）" -ForegroundColor Yellow
} else {
    $reqCu = Join-Path $RepoRoot "requirements-cu126.txt"
    & $Py -m pip install -r $reqCu --index-url $TorchIndex --extra-index-url $PypiIndex --disable-pip-version-check
    Assert-LastExit "torch/torchvision 安装"
    Write-Ok "torch 安装完成"
}

# ================================================================ 6. 其余依赖
Write-Step "6/7" "安装其余依赖（绘图 / 数值 / 测试）"
if ($SkipDeps) {
    Write-Host "    -- 按要求跳过（-SkipDeps）" -ForegroundColor Yellow
} else {
    $req = Join-Path $RepoRoot "requirements.txt"
    & $Py -m pip install -r $req --index-url $PypiIndex --disable-pip-version-check
    Assert-LastExit "非 torch 依赖安装"
    Write-Ok "依赖安装完成"
}

# ================================================================ 7. 验收
Write-Step "7/7" "验收：真实 import 与 CUDA 检查"

$verify = @"
import sys
print("python      :", sys.version.split()[0])

import torch
print("torch       :", torch.__version__)
print("cuda build  :", torch.version.cuda)
print("cudnn       :", torch.backends.cudnn.version())
print("cuda avail  :", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device      :", torch.cuda.get_device_name(0))
    print("capability  :", ".".join(str(x) for x in torch.cuda.get_device_capability(0)))
    free, total = torch.cuda.mem_get_info()
    print("vram total  : {:.1f} GiB".format(total / 2**30))
    print("vram free   : {:.1f} GiB".format(free / 2**30))
    print("bf16 support:", torch.cuda.is_bf16_supported())

import torchvision
print("torchvision :", torchvision.__version__)

import numpy
print("numpy       :", numpy.__version__)

import matplotlib
print("matplotlib  :", matplotlib.__version__)

import pandas, scipy, skimage, cv2, yaml, tqdm
print("pandas      :", pandas.__version__)
print("scipy       :", scipy.__version__)
print("skimage     :", skimage.__version__)
print("opencv      :", cv2.__version__)
print("pyyaml      :", yaml.__version__)
print("tqdm        :", tqdm.__version__)
"@

$verifyFile = Join-Path $CacheRoot "_verify_env.py"
Write-TextFile -Path $verifyFile -Content $verify
$out = & $Py $verifyFile 2>&1
$out | ForEach-Object { Write-Host ("    " + $_) }
Assert-LastExit "环境验收 import"

Write-Host ""
Write-Host "------------------------------------------------------------" -ForegroundColor Cyan
Write-Host " T1 安装脚本执行完毕。下一步运行：" -ForegroundColor Cyan
Write-Host "   .venv\Scripts\python.exe scripts\01_probe_env.py" -ForegroundColor White
Write-Host "   .venv\Scripts\python.exe -m pytest tests -v" -ForegroundColor White
Write-Host "------------------------------------------------------------" -ForegroundColor Cyan
