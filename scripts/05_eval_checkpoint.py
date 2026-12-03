"""scripts/05_eval_checkpoint.py —— 对已保存的检查点做独立评估

用途
----
1. **补算指标**：训练脚本只在最后评估一次测试集；若之后新增了指标
   （例如这次的 ECE），可以用本脚本对已有检查点重新计算，不必重训。
2. **统一口径**：所有模型都用同一段代码评估，避免"不同 run 用不同脚本"
   造成的不可比。
3. **为腐蚀评估预留入口**：Corruption Error 需要 CIFAR-10-C，
   目前数据尚未就绪（见 data/README.md）。本脚本已把该字段留为
   `null` + `status: pending`，等数据层完成后填入，**绝不填估算值**。

用法::

    .\\.venv\\Scripts\\python.exe scripts\\05_eval_checkpoint.py \
        --config configs/c3_mixup.yaml \
        --checkpoint runs/c3_mixup-s0-<timestamp>/ckpt_best.pth

输出::

    runs/<run_id>/eval_clean.json   （干净测试集指标）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.config import config_fingerprint, load_config, resolve_paths
from src.data import load_or_compute_norm_stats, prepare_datasets
from src.metrics import expected_calibration_error, maximum_calibration_error
from src.models import build_model, count_parameters
from src.train import build_dataloaders, build_criterion, evaluate
from src.utils import save_json, setup_logger


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="独立评估一个检查点")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--seed", type=int, default=None, help="覆盖配置中的种子（仅影响记录）")
    parser.add_argument("--allow-cpu", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]

    cfg = load_config(args.config)
    cfg = resolve_paths(cfg, repo_root)
    seed = int(args.seed if args.seed is not None else cfg["experiment"]["seed"])
    condition = str(cfg["augmentation"]["name"])

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"检查点不存在: {ckpt_path}")

    logger = setup_logger("eval_ckpt")
    logger.info("=" * 60)
    logger.info("独立评估")
    logger.info("  配置      : %s (fingerprint %s)", args.config, config_fingerprint(cfg))
    logger.info("  检查点    : %s", ckpt_path)
    logger.info("  条件      : %s", condition)

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA 不可用；如确需 CPU 评估请加 --allow-cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stats = load_or_compute_norm_stats(
        root=cfg["data"]["root"],
        val_size=int(cfg["data"]["val_size"]),
        cache_path=Path(cfg["data"]["root"]) / "norm_stats.json",
    )
    bundle = prepare_datasets(
        root=cfg["data"]["root"], stats=stats, condition=condition,
        val_size=int(cfg["data"]["val_size"]),
    )
    loaders = build_dataloaders(bundle, cfg["train"], cfg["data"], seed)

    model = build_model(cfg["model"]["name"], num_classes=int(cfg["model"]["num_classes"]))
    model.to(device)
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    logger.info("  参数量    : %s", f"{count_parameters(model):,}")
    logger.info("  epoch     : %s", checkpoint.get("epoch"))

    amp_dtype = None
    if bool(cfg["train"].get("amp", False)) and device.type == "cuda":
        amp_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[
            str(cfg["train"].get("amp_dtype", "bfloat16"))
        ]

    criterion = build_criterion(cfg["train"])
    n_bins = int(cfg.get("eval", {}).get("ece_bins", 15))

    test_stats = evaluate(model, loaders["test"], criterion, device, amp_dtype, collect=True)
    ece = expected_calibration_error(test_stats["confidences"], test_stats["correct"], n_bins)
    mce = maximum_calibration_error(test_stats["confidences"], test_stats["correct"], n_bins)

    logger.info("-" * 60)
    logger.info("干净 CIFAR-10 测试集（n=%d）", int(test_stats["n"]))
    logger.info("  loss          : %.4f", test_stats["loss"])
    logger.info("  accuracy      : %.2f%%", test_stats["acc"])
    logger.info("  ECE (%d bins) : %.4f (%.2f%%)", n_bins, ece, 100 * ece)
    logger.info("  MCE           : %.4f", mce)
    logger.info("-" * 60)
    logger.info("Corruption Error: 未计算 —— CIFAR-10-C 数据尚未就绪（见 data/README.md）")

    out = {
        "run_id": ckpt_path.parent.name,
        "condition": condition,
        "seed": seed,
        "checkpoint": str(ckpt_path),
        "config": args.config,
        "config_fingerprint": config_fingerprint(cfg),
        "epoch": checkpoint.get("epoch"),
        "n_params": count_parameters(model),
        "clean_accuracy": test_stats["acc"],
        "clean_loss": test_stats["loss"],
        "clean_n": int(test_stats["n"]),
        "ece": ece,
        "ece_percent": 100 * ece,
        "ece_bins": n_bins,
        "mce": mce,
        "corruption_error": None,
        "corruption_error_status": (
            "pending: 需要 CIFAR-10-C；官方 Zenodo 在本机被 DNS 阻断，"
            "镜像/自生成方案见 docs/experimental_protocol.md §2.2 与 T3"
        ),
    }
    out_path = save_json(out, ckpt_path.parent / "eval_clean.json")
    logger.info("已保存: %s", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
