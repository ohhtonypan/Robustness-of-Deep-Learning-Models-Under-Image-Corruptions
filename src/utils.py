"""src/utils.py —— 随机种子、运行环境记录、日志与结果落盘

对应实验协议的三条要求（PROJECT_RULES §2.6、协议 §14）：
    * 固定随机种子，并记录运行环境；
    * 训练结果保存为 CSV 或结构化日志；
    * 任何数字都能追溯到某次 run。

为什么种子需要"逐源"设置
------------------------
只在程序开头 `torch.manual_seed(seed)` 一次是**不够的**。常见失败模式：

    * DataLoader 的 worker 进程会各自复制父进程的 RNG 状态，
      导致"同种子但不同 worker 数"得到不同的数据顺序；
    * MixUp / AugMix 若与数据加载共用同一个 RNG 流，
      则改变 batch 数（例如换 epoch 数）会改变增强序列，
      使"只改 epoch 数"的消融实验实际改动了两个因素。

因此本模块把随机性拆成三条独立流，并提供一次性设置函数。
"""

from __future__ import annotations

import csv
import json
import logging
import os
import platform
import random
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# 1. 随机种子
# ---------------------------------------------------------------------------
def seed_everything(seed: int, deterministic: bool = False) -> None:
    """设置 Python / NumPy / PyTorch 的全局随机种子。

    参数
    ----
    seed : 非负整数。
    deterministic : 是否开启 cuDNN 确定性模式。
        开启后结果更可复现，但**会明显变慢**（部分卷积算法被禁用）。
        本项目的默认是 False：我们靠"多个种子"保证结论稳健，
        而不是靠"逐位复现单次训练"（见协议 §12）。

    注意
    ----
    本函数只负责**进程级**的全局种子。DataLoader worker、MixUp、AugMix
    应各自使用独立的 `np.random.default_rng(...)` / `torch.Generator`，
    不要共用这里的全局状态（原因见模块文档）。
    """
    if seed < 0:
        raise ValueError(f"seed 必须是非负整数，收到 {seed}")

    random.seed(seed)
    np.random.seed(seed)

    # torch 是可选依赖：metrics 等纯数值模块不应强制要求安装 torch
    try:
        import torch
    except ImportError:  # pragma: no cover - 仅在无 torch 环境中触发
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def make_rng(seed: int, stream: str) -> np.random.Generator:
    """为某个具体用途创建一个独立的随机数生成器。

    用 `seed` 与 `stream` 的名称派生出一个稳定的子种子，
    使"MixUp 的随机性"与"数据的随机性"互不影响。

    参数
    ----
    seed : 实验种子。
    stream : 用途标识，例如 "mixup"、"augmix"、"dataloader"。

    返回
    ----
    numpy Generator。同一个 (seed, stream) 总是给出同一串随机数。
    """
    # 把用途名折叠成一个整数偏移，保证不同 stream 互不相同且可复现
    offset = sum((i + 1) * ord(ch) for i, ch in enumerate(stream))
    return np.random.default_rng(seed * 1_000_003 + offset)


# ---------------------------------------------------------------------------
# 2. 运行环境记录
# ---------------------------------------------------------------------------
def git_commit(short: bool = True) -> str:
    """返回当前仓库的 commit hash；若有未提交改动则附加 "-dirty"。

    这一项是"结果可追溯"的关键：报告里的每个数字都应能对应到一个 commit。
    """
    def _run(args: list[str]) -> str:
        try:
            out = subprocess.run(
                args, capture_output=True, text=True, check=True, timeout=10
            )
            return out.stdout.strip()
        except (subprocess.SubprocessError, FileNotFoundError, OSError):
            return ""

    commit = _run(
        ["git", "rev-parse", "--short", "HEAD"] if short
        else ["git", "rev-parse", "HEAD"]
    )
    if not commit:
        return "unknown"
    dirty = _run(["git", "status", "--porcelain"])
    return f"{commit}-dirty" if dirty else commit


def environment_info() -> dict[str, Any]:
    """收集运行环境指纹，写入 `runs/<run_id>/env.txt`。

    只做"读取"，不修改任何全局状态，因此可以安全地在测试中调用。
    """
    info: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "git_commit": git_commit(),
    }

    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_cuda_build"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version()
        info["cuda_available"] = torch.cuda.is_available()
        # TF32 会改变数值结果，必须记录（见 ENVIRONMENT_REPORT §9.4）
        try:
            info["tf32_matmul"] = bool(torch.backends.cuda.matmul.allow_tf32)
        except AttributeError:  # pragma: no cover
            info["tf32_matmul"] = "unknown"
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            info["gpu"] = props.name
            info["gpu_capability"] = f"{props.major}.{props.minor}"
            info["gpu_total_gib"] = round(total_bytes / 1024**3, 2)
            info["gpu_free_gib"] = round(free_bytes / 1024**3, 2)
    except ImportError:  # pragma: no cover
        info["torch"] = "not installed"

    try:
        import torchvision

        info["torchvision"] = torchvision.__version__
    except ImportError:  # pragma: no cover
        info["torchvision"] = "not installed"

    for name in ("numpy", "pandas", "sklearn"):
        try:
            module = __import__(name)
            info[name] = getattr(module, "__version__", "?")
        except ImportError:  # pragma: no cover
            info[name] = "not installed"

    return info


# ---------------------------------------------------------------------------
# 3. 日志
# ---------------------------------------------------------------------------
def setup_logger(name: str, log_path: str | Path | None = None,
                 level: int = logging.INFO) -> logging.Logger:
    """建立一个同时输出到控制台与文件的 logger。

    为什么显式指定 `encoding="utf-8"`：
        本机 PowerShell 用系统代码页（GBK）解码子进程输出，
        用 shell 重定向 `> train.log` 会产生编码不一致的日志
        （见 ENVIRONMENT_REPORT §9.4）。这里由 Python 自己写文件，
        编码与平台无关。

    设计取舍：只挂一个 StreamHandler（stdout），因为 run 目录的日志
    已经由 FileHandler 覆盖；重复挂 handler 会导致每条日志打印多次。
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    # 幂等：重复调用不会累积 handler
    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream = logging.StreamHandler(stream=sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    return logger


# ---------------------------------------------------------------------------
# 4. 结果落盘
# ---------------------------------------------------------------------------
def save_json(obj: Any, path: str | Path) -> Path:
    """把结构化结果写成 JSON（UTF-8，缩进 2）。

    指标一律走 JSON 而不是写进日志文本：
    日志是给人看的，JSON 是给脚本聚合的。两者用途不同，不能混。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    return path


def append_csv_row(path: str | Path, row: dict[str, Any]) -> Path:
    """向 CSV 追加一行；文件不存在时用该行的键作为表头。

    为什么要"追加"而不是每次重写整个文件：
        实验是分批跑的（夜间批次），中途崩溃时已完成的 run 不应丢失。
        追加式写入让结果文件始终是"到目前为止真正跑完的部分"。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = path.is_file() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
    return path


def make_run_id(condition: str, seed: int) -> str:
    """生成 run 标识，格式：`{condition}-s{seed}-{yyyymmdd-hhmmss}`。

    与协议 §14 的命名规范一致。时间戳放在最后，便于按字典序近似按时间排序。
    """
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{condition}-s{seed}-{stamp}"
