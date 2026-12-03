"""src/train.py —— 训练入口（骨架）

当前状态
--------
本文件已实现**配置解析、种子设置、模型构造、变换构造、运行计划打印**，
但**训练循环本身尚未实现**（计划在 T4 完成）。

这不是"忘了写"，而是刻意的顺序：
    先把"一个 run 由哪些部分构成"固定下来（配置 → 种子 → 数据 → 模型 → 优化器 → 循环 → 落盘），
    再往里填循环体。否则很容易写出一个"能跑但无法复现"的脚本。

现在可以用的功能
----------------
`--dry-run` 会完整走一遍"读配置 → 建模型 → 统计参数量 → 建变换 → 打印计划"，
**不做任何训练**。这一条命令本身就是一个集成测试：

.. code-block:: powershell

    .\\.venv\\Scripts\\python.exe -m src.train --config configs/c4_augmix.yaml --dry-run

为什么用 `python -m src.train` 而不是 `python src/train.py`
    前者把仓库根目录放进 `sys.path`，使 `from src.config import ...` 可用；
    后者会因为 `src` 不在路径上而失败。这是初学者最常踩的坑之一。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 允许以 `python src/train.py` 的方式直接运行（把仓库根目录加入 sys.path）
if __package__ in (None, ""):  # pragma: no cover - 仅在直接执行脚本时触发
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import describe, load_config, resolve_paths
from src.data import CONDITIONS, build_transforms, load_cifar10
from src.models import build_model, count_parameters
from src.utils import environment_info, seed_everything, setup_logger


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="src.train",
        description="训练一个 ResNet-18(CIFAR) 模型。见 docs/experimental_protocol.md",
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="配置文件路径，例如 configs/c1_none.yaml",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="覆盖配置中的 experiment.seed（用于命令行快速换种子）",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="只打印运行计划，不进行训练",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["experiment"]["seed"] = args.seed
    cfg = resolve_paths(cfg, repo_root)

    seed = int(cfg["experiment"]["seed"])
    condition = str(cfg["augmentation"]["name"])
    if condition not in CONDITIONS:
        raise ValueError(f"配置中的 augmentation.name={condition!r} 不是合法条件: {list(CONDITIONS)}")

    logger = setup_logger("train")
    logger.info("=" * 60)
    logger.info("运行计划")
    logger.info("=" * 60)
    for line in describe(cfg).splitlines():
        logger.info(line)

    # ---- 1. 固定种子 ----
    seed_everything(seed, deterministic=bool(cfg["train"].get("deterministic", False)))

    # ---- 2. 记录环境 ----
    env = environment_info()
    logger.info(
        "环境: torch=%s cuda=%s gpu=%s cudnn=%s git=%s",
        env.get("torch"), env.get("cuda_available"),
        env.get("gpu", "-"), env.get("cudnn"), env.get("git_commit"),
    )

    # ---- 3. 构造模型 ----
    model = build_model(
        cfg["model"]["name"],
        num_classes=int(cfg["model"].get("num_classes", 10)),
    )
    n_params = count_parameters(model)
    logger.info("模型: %s  参数量=%s", cfg["model"]["name"], f"{n_params:,}")

    # ---- 4. 构造变换（用占位统计量；真实统计量在 T3 数据准备后生成） ----
    stats_path = Path(cfg["data"]["root"]) / "norm_stats.json"
    if stats_path.is_file():
        import json

        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        mean, std = stats["mean"], stats["std"]
        logger.info("归一化统计量: 从 %s 读取", stats_path)
    else:
        mean, std = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]
        logger.warning(
            "未找到 %s，暂用占位统计量 (0.5, 0.5, 0.5)。"
            "真实值必须由 45,000 张训练图计算（协议 §2.1）。", stats_path,
        )

    train_tf, eval_tf = build_transforms(condition, mean, std)
    logger.info("训练变换: %s", type(train_tf).__name__)

    # ---- 5. 计划（尚未实现的部分显式说明） ----
    if args.dry_run:
        logger.info("-" * 60)
        logger.info("DRY RUN：以上为运行计划。未进行任何训练、未下载数据。")
        logger.info("训练循环将在 T4 实现（见 docs/experimental_protocol.md §18）。")
        logger.info("计划产物目录: %s", cfg["experiment"]["output_dir"])
        logger.info("计划 epoch: %s，batch: %s",
                    cfg["train"]["epochs"], cfg["train"]["batch_size"])
        logger.info("计划种子数: %s", len(cfg["experiment"].get("seeds", [seed])))
        return 0

    # 训练循环（T4）
    raise NotImplementedError(
        "训练循环尚未实现（计划在 T4 完成）。"
        "目前请使用 --dry-run 验证配置与模型构造。"
    )


if __name__ == "__main__":
    raise SystemExit(main())
