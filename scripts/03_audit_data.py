"""scripts/03_audit_data.py —— 数据层体检（步骤 1–2）

这个脚本回答四个问题，每个都对应协议里的一条硬约束：

    A. 数据读取对不对？        —— 文件、大小、样本形态
    B. 张量维度对不对？        —— (B,3,32,32) / (B,) / 取值范围
    C. 划分有没有泄漏？        —— 互斥、覆盖、分层、变换隔离
    D. 归一化统计量来自哪里？  —— 必须只来自训练划分

为什么要单独写一个脚本而不是在 notebook 里点一遍：
    这四条都是"每次改数据层都必须重跑"的检查。写进脚本才能被重复执行、
    被 CI 调用、被写进报告。notebook 不能。

用法::

    .\\.venv\\Scripts\\python.exe scripts\\03_audit_data.py --download

退出码：0 = 全部通过；1 = 有检查项失败。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.data import (
    CIFAR10_CLASSES,
    CORRUPTION_NAMES,
    build_transforms,
    load_cifar10,
    load_or_compute_norm_stats,
    prepare_datasets,
    stratified_split_indices,
)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {name}" + (f"  -- {detail}" if detail else ""))


def section(title: str) -> None:
    print()
    print("=" * 74)
    print(f" {title}")
    print("=" * 74)


def main() -> int:
    parser = argparse.ArgumentParser(description="数据层体检")
    parser.add_argument("--root", type=str, default="data", help="数据根目录")
    parser.add_argument("--download", action="store_true", help="允许下载 CIFAR-10")
    args = parser.parse_args()

    root = Path(args.root)
    print(f"数据根目录: {root.resolve()}")

    # ---------------------------------------------------------------- A
    section("A. 数据读取")
    raw_train = load_cifar10(root, train=True, download=args.download)
    raw_test = load_cifar10(root, train=False, download=args.download)

    check("训练集样本数 == 50,000", len(raw_train) == 50_000, f"实际 {len(raw_train)}")
    check("测试集样本数 == 10,000", len(raw_test) == 10_000, f"实际 {len(raw_test)}")

    image, label = raw_train[0]
    check("单样本是 PIL Image", image.__class__.__name__ == "Image", image.__class__.__name__)
    check("图像尺寸为 32x32", image.size == (32, 32), str(image.size))
    check("图像模式为 RGB", image.mode == "RGB", image.mode)
    check("标签是 int 且落在 [0, 9]", isinstance(label, int) and 0 <= label <= 9,
          f"{label} ({CIFAR10_CLASSES[label]})")
    check("底层数组形状为 (50000, 32, 32, 3)", raw_train.data.shape == (50_000, 32, 32, 3),
          str(raw_train.data.shape))
    check("底层数组 dtype 为 uint8", raw_train.data.dtype == np.uint8,
          str(raw_train.data.dtype))

    labels_all = np.asarray(raw_train.targets)
    counts = np.bincount(labels_all, minlength=10)
    check("训练集类别完全均衡（每类 5,000）", counts.tolist() == [5000] * 10, str(counts.tolist()))

    # ---------------------------------------------------------------- D (先算统计量)
    section("D. 归一化统计量来源")
    stats_cache = root / "norm_stats.json"
    stats = load_or_compute_norm_stats(root, val_size=5000, cache_path=stats_cache)
    print(f"  缓存文件: {stats_cache}")
    print(f"  mean = {[round(v, 5) for v in stats['mean']]}")
    print(f"  std  = {[round(v, 5) for v in stats['std']]}")

    # 独立重算一次，确认缓存值确实来自"训练划分"而不是全量数据
    train_idx, val_idx = stratified_split_indices(labels_all, val_size=5000, seed=0)
    from src.data import compute_channel_stats

    recomputed = compute_channel_stats(raw_train.data[train_idx])
    same_as_cache = np.allclose(stats["mean"], recomputed["mean"], atol=1e-9)
    check("缓存统计量与训练划分重算结果一致", same_as_cache)

    full_stats = compute_channel_stats(raw_train.data)  # 全量（含 val）——仅用于对照，不采用
    differs_from_full = not np.allclose(stats["mean"], full_stats["mean"], atol=1e-6)
    check("统计量与“全量 50k”不同（证明只用了 45k）", differs_from_full,
          f"45k={[round(v,5) for v in stats['mean']]} vs 50k={[round(v,5) for v in full_stats['mean']]}")

    # ---------------------------------------------------------------- B
    section("B. 张量维度")

    train_tf, eval_tf = build_transforms("c2_basic", stats["mean"], stats["std"])
    tensor = train_tf(image)
    check("单样本张量形状 (3, 32, 32)", tuple(tensor.shape) == (3, 32, 32), str(tuple(tensor.shape)))
    check("张量 dtype 为 float32", tensor.dtype == torch.float32, str(tensor.dtype))
    check("张量取值在合理范围（非 NaN/Inf）", bool(torch.isfinite(tensor).all()))
    print(f"  单样本统计: min={tensor.min():.3f} max={tensor.max():.3f} "
          f"mean={tensor.mean():.3f} std={tensor.std():.3f}")

    bundle = prepare_datasets(
        root=root, stats=stats, condition="c2_basic",
        val_size=5000, download=False,
    )
    print(f"  split 大小: {bundle['sizes']}")

    from torch.utils.data import DataLoader

    loader = DataLoader(bundle["train"], batch_size=32, shuffle=False, num_workers=0)
    images, targets = next(iter(loader))
    check("batch 图像形状 (B, 3, 32, 32)", tuple(images.shape) == (32, 3, 32, 32), str(tuple(images.shape)))
    check("batch 标签形状 (B,)", tuple(targets.shape) == (32,), str(tuple(targets.shape)))
    check("batch 标签 dtype 为 int64", targets.dtype == torch.int64, str(targets.dtype))
    check("batch 标签取值在 [0, 9]", bool((targets >= 0).all() and (targets <= 9).all()),
          f"min={int(targets.min())} max={int(targets.max())}")

    # ---------------------------------------------------------------- C
    section("C. 划分与泄漏审计")

    check("train 大小 == 45,000", bundle["sizes"]["train"] == 45_000, str(bundle["sizes"]["train"]))
    check("val 大小 == 5,000", bundle["sizes"]["val"] == 5_000, str(bundle["sizes"]["val"]))
    check("test 大小 == 10,000", bundle["sizes"]["test"] == 10_000, str(bundle["sizes"]["test"]))

    train_ids = set(bundle["indices"]["train"].tolist())
    val_ids = set(bundle["indices"]["val"].tolist())
    check("train ∩ val == 空集", len(train_ids & val_ids) == 0, f"交集 {len(train_ids & val_ids)} 个")
    check("train ∪ val 覆盖全部 50,000 训练样本",
          len(train_ids | val_ids) == 50_000, f"并集 {len(train_ids | val_ids)} 个")

    val_labels = labels_all[bundle["indices"]["val"]]
    val_counts = np.bincount(val_labels, minlength=10)
    check("验证集分层均衡（每类 500）", val_counts.tolist() == [500] * 10, str(val_counts.tolist()))

    # 变换隔离：val 必须是确定性的（同一索引两次取样完全一致）
    a, _ = bundle["val"][0]
    b, _ = bundle["val"][0]
    check("验证集取样是确定性的", bool(torch.equal(a, b)))

    # 训练集必须**不是**确定性的（否则等于没增强）
    outs = [bundle["train"][0][0] for _ in range(8)]
    all_same = all(torch.equal(outs[0], o) for o in outs[1:])
    check("训练集取样是随机的（8 次不完全相同）", not all_same)

    # C1：训练集不增强，同一索引两次取样必须完全一致
    c1_bundle = prepare_datasets(root=root, stats=stats, condition="c1_none",
                                val_size=5000, download=False)
    c1a, _ = c1_bundle["train"][0]
    c1b, _ = c1_bundle["train"][0]
    check("C1 的训练取样与评估等价（确定性）", bool(torch.equal(c1a, c1b)))

    # ---- 归一化是否正确：必须用**评估变换**（无增强）来检查 ----
    # 教训：最初这里用的是训练变换，结果均值是 -0.28，被判定为"失败"。
    # 但那不是 bug —— RandomCrop(32, padding=4) 会在四周补 0（黑边），
    # 裁剪窗口随机移动时约 20%-25% 的像素来自这块补丁，
    # 而 0 在归一化空间里是 (0-mean)/std ≈ -1.99，所以均值自然被拉低。
    # 这是 CIFAR 标准增强的预期行为，不是归一化算错了。
    eval_batch = torch.stack([bundle["val"][i][0] for i in range(500)])
    eval_mean = eval_batch.mean(dim=[0, 2, 3])
    eval_std = eval_batch.std(dim=[0, 2, 3])
    check("验证集（无增强）归一化后通道均值≈0", bool((eval_mean.abs() < 0.05).all()),
          f"{[round(float(v), 4) for v in eval_mean]}")
    check("验证集（无增强）归一化后通道标准差≈1",
          bool(((eval_std > 0.97) & (eval_std < 1.03)).all()),
          f"{[round(float(v), 4) for v in eval_std]}")

    # ---- 训练变换的分布会因零填充而偏移：这是预期行为，仅作说明 ----
    train_batch = torch.stack([bundle["train"][i][0] for i in range(200)])
    train_mean = train_batch.mean(dim=[0, 2, 3])
    print(f"  [INFO] 训练变换（含随机裁剪零填充）后通道均值 = "
          f"{[round(float(v), 3) for v in train_mean]}")
    print("         该值偏离 0 是 RandomCrop(padding=4) 补 0 造成的，属预期；"
          "不参与判定。")

    # ---------------------------------------------------------------- 汇总
    section("汇总")
    print(f"  腐蚀类型数（供后续评测）: {len(CORRUPTION_NAMES)}")
    failed = [name for name, ok, _ in RESULTS if not ok]
    print(f"  检查项: {len(RESULTS)}  通过: {len(RESULTS) - len(failed)}  失败: {len(failed)}")
    if failed:
        print("  失败项:")
        for name in failed:
            print("   -", name)
        return 1
    print("\n  全部通过。可以进入训练。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
