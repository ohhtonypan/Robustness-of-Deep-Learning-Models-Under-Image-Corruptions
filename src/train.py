"""src/train.py —— 训练主流程（CIFAR-10 分类，ResNet-18）

流程总览
--------
    读配置 -> 固定种子 -> 建 run 目录 -> 存环境快照
           -> 建数据(train/val/test) -> 建模型 -> 优化器 -> 调度器 -> 损失
           -> 逐 epoch: 训练 -> 验证 -> 记录 -> 存检查点
           -> 用 best 检查点在**测试集**上评一次 -> 汇总落盘

三条纪律（对应实验协议）
----------------------
1. **验证集来自训练集**（45k/5k），永远不用测试集做任何选择。
   测试集只在训练全部结束后评估一次，且结果不参与任何决策。
2. **不覆盖已有结果**：run 目录名含时间戳；若已存在则直接报错。
3. **所有超参来自配置文件**，命令行只允许覆盖"运行控制类"参数
   （种子、epoch 上限、样本数上限、是否允许下载）。

用法
----
冒烟测试（几十秒，验证流程通畅）::

    .\\.venv\\Scripts\\python.exe -m src.train --config configs/c2_basic.yaml --smoke --download

少量 epoch 的短跑（真实数据、验证学习是否发生）::

    .\\.venv\\Scripts\\python.exe -m src.train --config configs/c2_basic.yaml --max-epochs 5 --download

完整训练（200 epoch，约 1 小时）::

    .\\.venv\\Scripts\\python.exe -m src.train --config configs/c2_basic.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

# 允许以 `python src/train.py` 的方式直接运行
if __package__ in (None, ""):  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.augment import mixup_batch, mixup_correct, mixup_loss
from src.config import config_fingerprint, describe, load_config, resolve_paths, save_config
from src.data import CONDITIONS, load_or_compute_norm_stats, prepare_datasets
from src.metrics import expected_calibration_error, maximum_calibration_error
from src.models import build_model, count_parameters
from src.utils import (
    append_csv_row,
    environment_info,
    make_run_id,
    save_json,
    seed_everything,
    setup_logger,
)


# ---------------------------------------------------------------------------
# 构建组件
# ---------------------------------------------------------------------------
def build_optimizer(model: nn.Module, train_cfg: dict[str, Any]) -> torch.optim.Optimizer:
    """构造 SGD 优化器，并把参数分成"衰减"与"不衰减"两组。

    为什么要分组
    -----------
    BatchNorm 的 γ/β 与偏置项不对应"输入特征的权重"，对它们做 weight decay
    会破坏归一化的尺度，通常没有必要。这一点在不同实现之间差异很大，
    所以协议 §5 明确固定为"只对权重矩阵衰减"，并把它写进配置
    （`weight_decay_on_bn_bias: false`），以保证四个条件完全一致。

    判定规则：张量维度 <= 1 的视为 BN 参数/偏置（卷积核是 4 维、线性层权重是 2 维）。
    """
    weight_decay = float(train_cfg["weight_decay"])
    apply_wd_to_all = bool(train_cfg.get("weight_decay_on_bn_bias", False))

    decay_params, no_decay_params = [], []
    for _, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (decay_params if param.ndim > 1 else no_decay_params).append(param)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": weight_decay if apply_wd_to_all else 0.0},
    ]

    optimizer_name = str(train_cfg.get("optimizer", "sgd")).lower()
    if optimizer_name != "sgd":
        raise ValueError(f"目前只实现了 sgd，收到 {optimizer_name!r}（协议 §5 固定为 SGD）")

    return torch.optim.SGD(
        groups,
        lr=float(train_cfg["lr"]),
        momentum=float(train_cfg["momentum"]),
        nesterov=bool(train_cfg.get("nesterov", True)),
    )


def build_scheduler(optimizer: torch.optim.Optimizer, train_cfg: dict[str, Any]):
    """学习率调度器。协议固定为 cosine annealing（退火到 0）。"""
    import torch.optim.lr_scheduler as lr_scheduler

    schedule = str(train_cfg.get("schedule", "cosine")).lower()
    epochs = int(train_cfg["epochs"])
    if schedule == "cosine":
        return lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0)
    if schedule == "none":
        return None
    raise ValueError(f"未知的 schedule={schedule!r}")


def build_criterion(train_cfg: dict[str, Any]) -> nn.Module:
    """损失函数：交叉熵（可选 label smoothing）。

    协议 §5 把 label_smoothing 固定为 0.0 —— 因为它本身是一种正则化，
    打开后会与"数据增强"这个自变量混淆。
    """
    return nn.CrossEntropyLoss(label_smoothing=float(train_cfg.get("label_smoothing", 0.0)))


def worker_init_fn(worker_id: int) -> None:
    """DataLoader worker 的种子初始化。

    ⚠️ 必须是**模块级函数**，不能定义在 `build_dataloaders` 内部。

    原因：Windows 上 DataLoader 用 spawn 启动 worker，父进程需要把
    `worker_init_fn` 通过 pickle 传给子进程。定义在函数内部的闭包
    （local function）**无法被 pickle**，会直接报：

        AttributeError: Can't get local object 'build_dataloaders.<locals>._worker_init'

    开发过程中真实踩到了这个坑：smoke test 用 num_workers=0 跑通了，
    换成 num_workers=4 立刻失败。所以 smoke test 也应覆盖多进程路径，
    并且 `tests/test_train.py` 里有一条 pickle 往返测试守着。

    作用：每个 worker 基于 torch 分配的 base_seed 派生自己的 numpy 种子，
    保证"同种子 + 同 worker 数"时数据增强序列可复现。
    """
    base = torch.initial_seed() % (2**32)
    np.random.seed((base + worker_id) % (2**32))


def build_dataloaders(
    datasets: dict,
    train_cfg: dict[str, Any],
    data_cfg: dict[str, Any],
    seed: int,
) -> dict[str, DataLoader]:
    """构造三个 DataLoader。

    可复现性的关键
    -------------
    * 训练集 `shuffle=True` 且传入 `generator`，保证数据顺序由种子决定；
    * `worker_init_fn` 让每个 worker 的随机种子也由同一个 generator 派生，
      否则 DataLoader 的 `num_workers > 0` 时增强的随机性不可复现。
    """
    batch_size = int(train_cfg["batch_size"])
    num_workers = int(data_cfg.get("num_workers", 0))
    pin_memory = bool(data_cfg.get("pin_memory", True)) and torch.cuda.is_available()

    generator = torch.Generator()
    generator.manual_seed(seed)

    common = dict(
        num_workers=num_workers,
        pin_memory=pin_memory,
        # persistent_workers=True 会保活 worker。在 Windows + spawn 下，
        # 主进程退出时若 worker 仍持有 IPC 句柄，偶发卡在关闭阶段。
        # 而 CIFAR-10 每个 epoch 只有 ~350 个 batch，重建 worker 的代价
        # （约 1-2 秒）可以接受，因此默认关闭。
        persistent_workers=bool(data_cfg.get("persistent_workers", False)) and num_workers > 0,
        worker_init_fn=worker_init_fn if num_workers > 0 else None,
    )

    return {
        "train": DataLoader(
            datasets["train"], batch_size=batch_size, shuffle=True,
            generator=generator, drop_last=False, **common,
        ),
        "val": DataLoader(datasets["val"], batch_size=batch_size, shuffle=False, **common),
        "test": DataLoader(datasets["test"], batch_size=batch_size, shuffle=False, **common),
    }


# ---------------------------------------------------------------------------
# 单个 epoch
# ---------------------------------------------------------------------------
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    grad_clip: float | None = None,
    mixup_alpha: float | None = None,
) -> dict[str, float]:
    """训练一个 epoch，返回平均损失与准确率。

    参数
    ----
    amp_dtype : `torch.bfloat16` 等；None 表示关闭混合精度。
        用 bfloat16 时**不需要** GradScaler：bf16 的指数范围与 fp32 相同，
        不存在 fp16 那种梯度下溢问题。
    mixup_alpha : 为 None 时按普通训练（C1/C2）；
        给定值时对该 batch 施加 MixUp（C3）。默认 None，保持向后兼容。

    返回
    ----
    {"loss": 平均交叉熵, "acc": 准确率百分数, "n": 样本数}

    注意 MixUp 下 `acc` 的含义
    -------------------------
    混合样本没有唯一真标签，因此按官方实现的口径统计：
    `acc = lam * P(预测==y_a) + (1-lam) * P(预测==y_b)`。
    这个数可与不做 MixUp 的条件横向比较量级，但**不是**真实分类准确率。
    真实准确率只在验证集/测试集上（不混合）测量。
    """
    model.train()
    running_loss = 0.0
    correct = 0.0
    total = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        # ---- MixUp：在 forward 之前改写 batch 与标签 ----
        if mixup_alpha is not None:
            images, targets_a, targets_b, lam = mixup_batch(images, targets, mixup_alpha)

        optimizer.zero_grad(set_to_none=True)

        if amp_dtype is not None:
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                logits = model(images)
                loss = (mixup_loss(criterion, logits, targets_a, targets_b, lam)
                        if mixup_alpha is not None else criterion(logits, targets))
        else:
            logits = model(images)
            loss = (mixup_loss(criterion, logits, targets_a, targets_b, lam)
                    if mixup_alpha is not None else criterion(logits, targets))

        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        # loss 是 batch 内的平均值，按样本数加权还原总和
        batch_n = targets.size(0)
        running_loss += float(loss.detach()) * batch_n
        if mixup_alpha is not None:
            correct += mixup_correct(logits.detach(), targets_a, targets_b, lam)
        else:
            correct += float((logits.detach().argmax(dim=1) == targets).sum().item())
        total += batch_n

    return {
        "loss": running_loss / max(total, 1),
        "acc": 100.0 * correct / max(total, 1),
        "n": float(total),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    collect: bool = False,
) -> dict:
    """在一个数据集上评估（不更新参数、不建计算图）。

    评估模式会切换 BatchNorm 的统计量为滑动平均、关闭 Dropout。
    这里用 `model.eval()` 显式切换，`@torch.no_grad()` 减少显存占用。

    参数
    ----
    collect : 为 True 时额外返回每个样本的**置信度**与**是否正确**，
        供计算 ECE（期望校准误差）使用。默认 False，避免无谓的内存占用。

    返回
    ----
    {"loss", "acc", "n"}；当 collect=True 时额外包含
    {"confidences": np.ndarray, "correct": np.ndarray}
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    confidences: list[np.ndarray] = []
    correctness: list[np.ndarray] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if amp_dtype is not None:
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                logits = model(images)
                loss = criterion(logits, targets)
        else:
            logits = model(images)
            loss = criterion(logits, targets)

        batch_n = targets.size(0)
        running_loss += float(loss.detach()) * batch_n
        predicted = logits.argmax(dim=1)
        correct += int((predicted == targets).sum().item())
        total += batch_n

        if collect:
            # 置信度 = 最大 softmax 概率。logits 可能是 bf16，先转 fp32 再归一化，
            # 否则 bf16 的 softmax 会带来额外误差，影响 ECE 的分箱。
            probs = torch.softmax(logits.detach().float(), dim=1)
            confidences.append(probs.max(dim=1).values.cpu().numpy())
            correctness.append((predicted == targets).cpu().numpy())

    result: dict = {
        "loss": running_loss / max(total, 1),
        "acc": 100.0 * correct / max(total, 1),
        "n": float(total),
    }
    if collect:
        result["confidences"] = np.concatenate(confidences) if confidences else np.array([])
        result["correct"] = np.concatenate(correctness) if correctness else np.array([])
    return result


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="src.train",
        description="训练 ResNet-18(CIFAR) —— 见 docs/experimental_protocol.md",
    )
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--seed", type=int, default=None, help="覆盖 experiment.seed")
    parser.add_argument("--max-epochs", type=int, default=None, help="只跑前 N 个 epoch（调试用）")
    parser.add_argument("--download", action="store_true", help="允许联网下载 CIFAR-10")
    parser.add_argument("--allow-cpu", action="store_true", help="CUDA 不可用时仍继续（很慢）")
    parser.add_argument("--smoke", action="store_true",
                        help="冒烟测试：2 epoch + 极小样本，几十秒内验证流程")
    parser.add_argument("--limit-train", type=int, default=None, help="限制训练样本数（调试）")
    parser.add_argument("--limit-val", type=int, default=None, help="限制验证样本数（调试）")
    parser.add_argument("--limit-test", type=int, default=None, help="限制测试样本数（调试）")
    parser.add_argument("--num-workers", type=int, default=None,
                        help="覆盖 data.num_workers（0 表示主进程加载，无多进程开销）")
    return parser


def _apply_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """把命令行里"运行控制类"的覆盖写进配置副本。

    刻意**不**允许覆盖 lr / weight_decay 等训练超参：
    那些必须改配置文件，这样每份配置都能被指纹化、被审查。
    """
    cfg = json.loads(json.dumps(cfg))  # 深拷贝（配置本身可 JSON 序列化）

    if args.seed is not None:
        cfg["experiment"]["seed"] = int(args.seed)
    if args.max_epochs is not None:
        cfg["train"]["epochs"] = int(args.max_epochs)

    if args.smoke:
        cfg["train"]["epochs"] = 2
        cfg["train"]["batch_size"] = min(64, int(cfg["train"]["batch_size"]))
        # smoke 默认走 2 个 worker，以覆盖真实的多进程路径
        # （曾经用 0，漏掉了 Windows spawn 下 worker_init_fn 不可 pickle 的错误）。
        cfg["data"]["num_workers"] = min(2, int(cfg["data"].get("num_workers", 0)))
        cfg["debug"] = {"limit_train": 512, "limit_val": 256, "limit_test": 1000}

    # 显式的 --num-workers 优先级最高，便于在 smoke 之外单独测试 worker 数
    if args.num_workers is not None:
        cfg["data"]["num_workers"] = int(args.num_workers)

    for key, value in (
        ("limit_train", args.limit_train),
        ("limit_val", args.limit_val),
        ("limit_test", args.limit_test),
    ):
        if value is not None:
            cfg.setdefault("debug", {})[key] = int(value)

    return cfg


def create_run_dir(output_dir: str | Path, run_id: str) -> Path:
    """创建本次运行的输出目录；若已存在则**拒绝覆盖**。

    为什么单独抽成函数
    -----------------
    这条规则（协议 §18：不覆盖已有实验结果）如果散落在 main() 里，
    就没法被单元测试覆盖。抽出来之后可以写一条测试：
    "第二次创建同名目录必须抛 FileExistsError"。

    `exist_ok=False` 是刻意的：实验产物一旦被覆盖就无法恢复，
    而重新跑一次训练只需 1 小时。
    """
    run_dir = Path(output_dir) / run_id
    if run_dir.exists():
        raise FileExistsError(f"run 目录已存在，拒绝覆盖：{run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]

    cfg = _apply_overrides(load_config(args.config), args)
    cfg = resolve_paths(cfg, repo_root)

    seed = int(cfg["experiment"]["seed"])
    condition = str(cfg["augmentation"]["name"])
    if condition not in CONDITIONS:
        raise ValueError(f"非法的 augmentation.name={condition!r}；可用 {list(CONDITIONS)}")

    # ---- 设备 ----
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError(
            "CUDA 不可用。训练会静默退化到 CPU（慢 10-20 倍），因此默认拒绝执行。\n"
            "若确认要用 CPU，请加 --allow-cpu。\n"
            "排查：python -c \"import torch; print(torch.__version__, torch.cuda.is_available())\""
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- run 目录：绝不覆盖已有结果 ----
    run_id = make_run_id(condition, seed)
    run_dir = create_run_dir(cfg["experiment"]["output_dir"], run_id)

    logger = setup_logger(f"train.{run_id}", run_dir / "train.log")
    logger.info("=" * 70)
    logger.info("run_id      : %s", run_id)
    logger.info("配置        : %s", args.config)
    for line in describe(cfg).splitlines():
        logger.info(line)
    logger.info("=" * 70)

    # ---- 种子与环境 ----
    deterministic = bool(cfg["train"].get("deterministic", False))
    seed_everything(seed, deterministic=deterministic)

    env = environment_info()
    (run_dir / "env.txt").write_text(
        "\n".join(f"{k}: {v}" for k, v in env.items()), encoding="utf-8"
    )
    (run_dir / "seed.txt").write_text(
        f"seed: {seed}\ndeterministic: {deterministic}\n"
        f"split_seed: 0  (固定，与实验种子解耦)\n",
        encoding="utf-8",
    )
    save_config(cfg, run_dir / "config.yaml")
    logger.info("device=%s torch=%s cuda=%s gpu=%s",
                device, env.get("torch"), env.get("cuda_available"), env.get("gpu", "-"))

    # ---- 数据 ----
    # 顺序很重要：先算归一化统计量（只从训练划分），再建变换，最后装配数据集。
    # 若反过来（先用占位统计量建数据集、再重建），就会把数据从磁盘读两遍，
    # 而且"占位统计量"一旦被遗漏就会静默进入训练。
    stats_cache = Path(cfg["data"]["root"]) / "norm_stats.json"
    debug = cfg.get("debug", {})
    try:
        stats = load_or_compute_norm_stats(
            root=cfg["data"]["root"],
            val_size=int(cfg["data"]["val_size"]),
            cache_path=stats_cache,
            download=args.download,
        )
    except RuntimeError as exc:
        logger.error("数据缺失或下载失败：%s", exc)
        logger.error("请在首次运行时加 --download，或参见 data/README.md")
        raise

    bundle = prepare_datasets(
        root=cfg["data"]["root"],
        stats=stats,
        condition=condition,
        val_size=int(cfg["data"]["val_size"]),
        download=args.download,
        limit_train=debug.get("limit_train"),
        limit_val=debug.get("limit_val"),
        limit_test=debug.get("limit_test"),
    )
    logger.info("数据: train=%d val=%d test=%d", bundle["sizes"]["train"],
                bundle["sizes"]["val"], bundle["sizes"]["test"])
    logger.info("归一化统计量: mean=%s std=%s",
                [round(v, 4) for v in bundle["stats"]["mean"]],
                [round(v, 4) for v in bundle["stats"]["std"]])

    loaders = build_dataloaders(bundle, cfg["train"], cfg["data"], seed)

    # ---- 小样本时的 BatchNorm 警告 ----
    # BatchNorm 在训练时用 batch 统计量（所以训练是正常的），
    # 但在 eval 时用**滑动平均统计量**。后者的更新速率是 momentum=0.1，
    # 大约需要上百个 batch 才能接近真实分布。
    # 若训练 batch 数太少（例如 smoke test），滑动统计量严重欠拟合，
    # eval 时的激活会被错误放大，表现为 loss 异常巨大、准确率等于随机。
    n_train_batches = len(loaders["train"])
    if n_train_batches < 50:
        logger.warning(
            "训练集只有 %d 个 batch。BatchNorm 的滑动统计量需要约上百个 batch 才能收敛，"
            "因此本次运行的**验证/测试 loss 与准确率没有意义**（通常会看到异常大的 loss）。"
            "这只用于验证流程是否跑通，不可用于任何科学结论。",
            n_train_batches,
        )

    # ---- 模型 / 损失 / 优化器 / 调度器 ----
    model = build_model(cfg["model"]["name"], num_classes=int(cfg["model"]["num_classes"]))
    model.to(device)
    n_params = count_parameters(model)
    logger.info("模型: %s  参数量=%s", cfg["model"]["name"], f"{n_params:,}")

    criterion = build_criterion(cfg["train"])
    optimizer = build_optimizer(model, cfg["train"])
    scheduler = build_scheduler(optimizer, cfg["train"])

    # ---- MixUp 配置（C3 才有；C1/C2/C4 为 None）----
    mixup_cfg = cfg["augmentation"].get("mixup")
    mixup_alpha: float | None = None
    if mixup_cfg is not None:
        mixup_alpha = float(mixup_cfg["alpha"])
        if mixup_alpha <= 0:
            raise ValueError(f"mixup.alpha 必须为正，收到 {mixup_alpha}")
        if str(mixup_cfg.get("_status", "")).startswith("PENDING"):
            logger.warning(
                "配置中的 mixup.alpha 仍标记为 PENDING（未核实）。"
                "本次运行会照常进行，但该值不得用于最终报告。"
            )
        logger.info("MixUp: alpha=%.3f（批次级混合，不增加前向次数）", mixup_alpha)
    else:
        logger.info("MixUp: 关闭")

    amp_dtype = None
    if bool(cfg["train"].get("amp", False)) and device.type == "cuda":
        amp_dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
        }[str(cfg["train"].get("amp_dtype", "bfloat16"))]
    logger.info("AMP: %s", amp_dtype)

    epochs = int(cfg["train"]["epochs"])
    grad_clip = cfg["train"].get("grad_clip")
    epoch_csv = run_dir / "epoch_metrics.csv"

    # ---- 训练循环 ----
    best_val_acc = -math.inf
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t_epoch = time.perf_counter()
        lr_now = optimizer.param_groups[0]["lr"]

        train_stats = train_one_epoch(
            model, loaders["train"], criterion, optimizer, device, amp_dtype,
            grad_clip=None if grad_clip is None else float(grad_clip),
            mixup_alpha=mixup_alpha,
        )
        val_stats = evaluate(model, loaders["val"], criterion, device, amp_dtype)

        if scheduler is not None:
            scheduler.step()

        elapsed = time.perf_counter() - t_epoch
        row = {
            "epoch": epoch,
            "lr": lr_now,
            "train_loss": round(train_stats["loss"], 6),
            "train_acc": round(train_stats["acc"], 4),
            "val_loss": round(val_stats["loss"], 6),
            "val_acc": round(val_stats["acc"], 4),
            "train_n": int(train_stats["n"]),
            "val_n": int(val_stats["n"]),
            "epoch_seconds": round(elapsed, 2),
        }
        history.append(row)
        append_csv_row(epoch_csv, row)

        logger.info(
            "epoch %3d/%d | lr %.5f | train loss %.4f acc %6.2f%% | "
            "val loss %.4f acc %6.2f%% | %.1fs",
            epoch, epochs, lr_now, row["train_loss"], row["train_acc"],
            row["val_loss"], row["val_acc"], elapsed,
        )

        # 检查点：last 每轮覆盖（同一 run 内），best 只在验证集提升时写
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "best_val_acc": best_val_acc,
                "config_fingerprint": config_fingerprint(cfg),
                "condition": condition,
                "seed": seed,
            },
            run_dir / "ckpt_last.pth",
        )
        if val_stats["acc"] > best_val_acc:
            best_val_acc = val_stats["acc"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "val_acc": best_val_acc,
                    "config_fingerprint": config_fingerprint(cfg),
                    "condition": condition,
                    "seed": seed,
                },
                run_dir / "ckpt_best.pth",
            )
            logger.info("        ^ 新的最佳验证准确率，已保存 ckpt_best.pth")

    total_seconds = time.perf_counter() - t_start

    # ---- 测试集：只在最后评估一次 ----
    best_path = run_dir / "ckpt_best.pth"
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    logger.info("已加载最佳检查点（epoch %d, val_acc %.2f%%）",
                checkpoint["epoch"], checkpoint["val_acc"])

    test_stats = evaluate(model, loaders["test"], criterion, device, amp_dtype, collect=True)

    # ---- 校准（ECE）：用测试集的置信度与正确性计算 ----
    n_bins = int(cfg.get("eval", {}).get("ece_bins", 15))
    test_ece = expected_calibration_error(
        test_stats["confidences"], test_stats["correct"], n_bins=n_bins
    )
    test_mce = maximum_calibration_error(
        test_stats["confidences"], test_stats["correct"], n_bins=n_bins
    )
    logger.info("=" * 70)
    logger.info("测试集（干净 CIFAR-10，只在最后评估一次）")
    logger.info("  loss     : %.4f", test_stats["loss"])
    logger.info("  accuracy : %.2f%%  (n=%d)", test_stats["acc"], int(test_stats["n"]))
    logger.info("  ECE      : %.4f  (%.2f%%，%d 个分箱)", test_ece, 100 * test_ece, n_bins)
    logger.info("  MCE      : %.4f", test_mce)
    logger.info("  训练总耗时: %.1f 秒 (%.2f 分钟)", total_seconds, total_seconds / 60)
    logger.info("=" * 70)

    summary = {
        "run_id": run_id,
        "condition": condition,
        "seed": seed,
        "config": args.config,
        "config_fingerprint": config_fingerprint(cfg),
        "device": str(device),
        "n_params": n_params,
        "epochs": epochs,
        "mixup_alpha": mixup_alpha,
        "best_val_acc": best_val_acc,
        "best_epoch": checkpoint["epoch"],
        "test_loss": test_stats["loss"],
        "test_acc": test_stats["acc"],
        "test_n": int(test_stats["n"]),
        "test_ece": test_ece,
        "test_mce": test_mce,
        "ece_bins": n_bins,
        "total_seconds": round(total_seconds, 2),
        "seconds_per_epoch": round(total_seconds / max(epochs, 1), 2),
        "history": history,
    }
    save_json(summary, run_dir / "metrics.json")
    logger.info("结果已保存: %s", run_dir / "metrics.json")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
