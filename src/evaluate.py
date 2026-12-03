"""src/evaluate.py —— 评测入口（骨架）

当前状态
--------
已实现：配置解析、指标定义清单打印、评测计划生成。
未实现：实际的腐蚀数据加载与逐条件推理（依赖 T3 的 CIFAR-10-C 加载器）。

评测流程（协议 §8）
------------------
对于模型 $m$ 与每个 (腐蚀 $c$, severity $s$) 条件：

    1. 取该条件下的 10,000 张图；
    2. 前向得到预测，统计正确数 → 单条件准确率 $a_{c,s}$；
    3. 组成 (19, 5) 的准确率矩阵；
    4. 交给 `src.metrics` 计算 MCA / mCE_raw / rCE / 置信区间。

**本文件不实现指标计算**，只负责"把数据喂给指标函数"。
指标逻辑全部在 `src.metrics` 里，因为那是纯函数、可被独立测试。

泄漏防护（协议 §3.2 L2/L6）
--------------------------
本脚本**不允许修改任何训练相关的配置**。它只读取配置、
加载检查点、跑推理。若评测结果不理想就回头改超参，
那属于协议禁止的行为（一次性锁定原则）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import config_fingerprint, load_config, resolve_paths
from src.data import CORRUPTION_NAMES
from src.utils import setup_logger

# 评测将产出的指标（键名与 src.metrics.summarize_corruption_results 一致）
PLANNED_METRICS: tuple[tuple[str, str], ...] = (
    ("mca", "Mean Corruption Accuracy，百分数；19×5 个条件准确率的平均"),
    ("mce_raw", "平均腐蚀误差，百分点；= 100 - MCA"),
    ("rce", "相对 C1 基线的腐蚀误差比值；仅项目内部可比"),
    ("mca_bootstrap_ci95", "MCA 的 bootstrap 95% 区间"),
    ("per_corruption_error", "逐腐蚀误差（19 个值），用于剖面图"),
    ("severity_accuracy", "逐 severity 准确率（5 个值），用于曲线图"),
    ("clean_accuracy", "CIFAR-10 测试集上的干净准确率（单独报告）"),
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="src.evaluate",
        description="在 CIFAR-10-C 上评测一个检查点。见 docs/experimental_protocol.md §8",
    )
    parser.add_argument("--config", type=str, required=True,
                        help="与训练时完全相同的配置文件路径")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="检查点路径；缺省时按 run_id 在 runs/ 下查找（T4 实现）")
    parser.add_argument("--realization", type=int, default=0,
                        help="使用第几个腐蚀实现（0 = 主实验使用的那个）")
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印评测计划，不加载数据与检查点")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(args.config)
    cfg = resolve_paths(cfg, repo_root)

    logger = setup_logger("evaluate")
    logger.info("=" * 60)
    logger.info("评测计划")
    logger.info("=" * 60)
    logger.info("配置: %s", args.config)
    logger.info("指纹: %s  （必须与训练时一致）", config_fingerprint(cfg))
    logger.info("条件: %s", cfg["augmentation"]["name"])
    logger.info("腐蚀实现: seed%s", args.realization)
    logger.info("腐蚀类型数: %d，severity 数: 5，合计条件数: %d",
                len(CORRUPTION_NAMES), len(CORRUPTION_NAMES) * 5)
    logger.info("单模型推理量: %d 张图", len(CORRUPTION_NAMES) * 5 * 10_000)

    logger.info("-" * 60)
    logger.info("将计算的指标：")
    for key, desc in PLANNED_METRICS:
        logger.info("  %-24s %s", key, desc)

    if args.dry_run:
        logger.info("-" * 60)
        logger.info("DRY RUN：未加载数据、未加载检查点、未做推理。")
        logger.info("实际评测将在 T3 提供 CIFAR-10-C 加载器之后实现。")
        return 0

    raise NotImplementedError(
        "评测流程尚未实现：依赖 T3 的 CIFAR-10-C 加载器（src/data.py::load_cifar10c）。"
        "目前请使用 --dry-run 检查评测计划。"
    )


if __name__ == "__main__":
    raise SystemExit(main())
