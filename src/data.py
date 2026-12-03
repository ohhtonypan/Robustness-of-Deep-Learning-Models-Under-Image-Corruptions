"""src/data.py —— 数据集、数据划分与变换

本模块负责实验协议的 §2（数据）与 §3（划分与泄漏审计）。

三条硬规则（协议 §3.2）
----------------------
1. **CIFAR-10 没有官方验证集**，所以从 50,000 训练集中切出 5,000 作为验证集。
   若用 10,000 测试集做任何选择，就会经由"同源"污染 CIFAR-10-C 主指标
   ——因为 CIFAR-10-C 正是**同样这 10,000 张测试图**加了腐蚀。
2. **归一化统计量只从训练划分计算**。
3. **CIFAR-10-C 只允许在超参冻结后被触碰一次**（本模块只提供加载接口，
   训练代码不允许接收它的路径，见协议 §15 检查 1）。

关于 C3/C4 的增强位置
--------------------
C3（MixUp）与 C4（AugMix）的额外增强是**在批次层面**施加的
（MixUp 混合两个样本、AugMix 混合增强链），
因此它们在**图像层面**的 transform 与 C2 完全相同。
这样"换条件"只改变一个因素，符合协议 §6.1 的嵌套设计。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

# 官方 CIFAR-10 的类名（顺序即标签顺序 0..9）
CIFAR10_CLASSES: tuple[str, ...] = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)

# 官方 CIFAR-10-C 的 19 种腐蚀，顺序取自官方生成脚本 make_cifar_c.py 的字典
# （一手来源，见 docs/experimental_protocol.md §2.2.1）。
CORRUPTION_NAMES: tuple[str, ...] = (
    "gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
    "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
    "elastic_transform", "pixelate", "jpeg_compression",
    "speckle_noise", "gaussian_blur", "spatter", "saturate",
)

# 四种实验条件（协议 §6）
CONDITIONS: tuple[str, ...] = ("c1_none", "c2_basic", "c3_mixup", "c4_augmix")

# 只有这三种条件使用图像级随机增强；C1 完全无增强
_AUGMENTED_CONDITIONS = frozenset({"c2_basic", "c3_mixup", "c4_augmix"})


@dataclass(frozen=True)
class SplitSpec:
    """数据划分规模。默认值与协议 §3.1 一致。

    >>> SplitSpec().train_size
    45000
    """

    total_train: int = 50_000
    val_size: int = 5_000

    @property
    def train_size(self) -> int:
        return self.total_train - self.val_size


# ---------------------------------------------------------------------------
# 1. 数据划分
# ---------------------------------------------------------------------------
def stratified_split_indices(
    targets: Any,
    val_size: int,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """按类别分层地从训练集中切出验证集索引。

    参数
    ----
    targets : 长度为 N 的类别标签（list 或 ndarray）。
    val_size : 验证集总样本数。会在各类之间尽量均分。
    seed : 随机种子。同一个 seed 总是给出同一划分。

    返回
    ----
    (train_indices, val_indices)，均为**升序**的 int64 数组。
    升序保证后续按索引取数据时内存访问模式稳定，也让结果易于比较。

    为什么分层
    ---------
    随机切分可能让某些类别在验证集里偏多/偏少，从而让验证准确率的
    方差变大。分层切分消除这个噪声源，代价只是一次排序。

    抛出
    ------
    ValueError
        val_size 非法（<=0 或不小于样本总数）。

    >>> t = [0, 0, 1, 1]
    >>> tr, va = stratified_split_indices(t, val_size=2, seed=0)
    >>> len(tr), len(va)
    (2, 2)
    """
    labels = np.asarray(targets)
    n = labels.shape[0]
    if not 0 < val_size < n:
        raise ValueError(f"val_size 必须在 (0, {n}) 之间，收到 {val_size}")

    classes, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    n_classes = classes.size

    # 每个类别分到 val_size / n_classes 个，余数依次补给前几个类别
    base = val_size // n_classes
    remainder = val_size % n_classes
    quota = [base + (1 if i < remainder else 0) for i in range(n_classes)]

    rng = np.random.default_rng(seed)
    val_parts: list[np.ndarray] = []
    train_parts: list[np.ndarray] = []

    for class_index in range(n_classes):
        members = np.flatnonzero(inverse == class_index)
        if quota[class_index] > members.size:
            raise ValueError(
                f"类别 {classes[class_index]} 只有 {members.size} 个样本，"
                f"但需要切出 {quota[class_index]} 个作为验证集"
            )
        shuffled = rng.permutation(members)
        val_parts.append(shuffled[: quota[class_index]])
        train_parts.append(shuffled[quota[class_index]:])
        _ = counts  # 仅用于上面的一致性检查，保留以便调试

    val_indices = np.sort(np.concatenate(val_parts)).astype(np.int64)
    train_indices = np.sort(np.concatenate(train_parts)).astype(np.int64)
    return train_indices, val_indices


# ---------------------------------------------------------------------------
# 2. 归一化统计量
# ---------------------------------------------------------------------------
def compute_channel_stats(images_uint8: np.ndarray) -> dict[str, list[float]]:
    """从训练图像计算每通道的均值与标准差（取值域 [0, 1]）。

    参数
    ----
    images_uint8 : 形状 (N, 32, 32, 3) 的 uint8 数组（CIFAR 的原生布局）。

    返回
    ----
    {"mean": [3 个浮点], "std": [3 个浮点]}

    为什么要自己算
    -------------
    网上常见的 `mean=(0.4914, 0.4822, 0.4465)` 这组数字来源不明，
    有些仓库是在**测试集**上算的——那就是泄漏。
    自己从训练划分算一次，并把结果写进 `results/metrics/norm_stats.json`，
    是唯一能自证清白的方式。

    抛出
    ------
    ValueError
        输入形状或 dtype 不符。

    >>> import numpy as np
    >>> stats = compute_channel_stats(np.full((4, 32, 32, 3), 128, dtype=np.uint8))
    >>> round(stats["mean"][0], 3)
    0.502
    """
    arr = np.asarray(images_uint8)
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError(f"期望 (N, H, W, 3)，收到 {arr.shape}")
    if arr.dtype != np.uint8:
        raise ValueError(f"期望 uint8 输入，收到 {arr.dtype}")

    flat = arr.reshape(-1, 3).astype(np.float64) / 255.0
    return {
        "mean": flat.mean(axis=0).tolist(),
        "std": flat.std(axis=0).tolist(),
    }


# ---------------------------------------------------------------------------
# 3. 变换
# ---------------------------------------------------------------------------
def build_transforms(
    condition: str,
    mean: list[float] | tuple[float, ...],
    std: list[float] | tuple[float, ...],
) -> tuple[transforms.Compose, transforms.Compose]:
    """按实验条件构造 (训练变换, 评估变换)。

    参数
    ----
    condition : 见 `CONDITIONS`。
    mean, std : 3 通道的归一化统计量（由 `compute_channel_stats` 得到）。

    返回
    ----
    (train_transform, eval_transform)

    设计说明
    --------
    * **评估变换对所有条件完全相同**：只有 ToTensor + Normalize。
      这保证 val/test 的数据分布不受条件影响（否则比较就不公平）。
    * C1 的训练变换与评估变换相同 —— 这正是"完全无增强"的定义。
    * C2/C3/C4 共享同一套基础增强；C3/C4 的差异在批次层面实现。

    抛出
    ------
    ValueError
        未知的条件名。

    >>> tr, ev = build_transforms("c1_none", [0.5] * 3, [0.5] * 3)
    >>> type(tr).__name__
    'Compose'
    """
    if condition not in CONDITIONS:
        raise ValueError(f"未知条件 {condition!r}；可用: {list(CONDITIONS)}")

    mean_t = tuple(float(v) for v in mean)
    std_t = tuple(float(v) for v in std)
    if len(mean_t) != 3 or len(std_t) != 3:
        raise ValueError("mean/std 必须是 3 个通道")

    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean_t, std_t),
    ])

    if condition not in _AUGMENTED_CONDITIONS:
        return eval_tf, eval_tf

    train_tf = transforms.Compose([
        # padding=4 是 CIFAR 的标准做法：先把 32×32 补到 40×40 再随机裁回 32×32，
        # 提供平移不变性。padding_mode 必须固定（这里是默认的常量 0），
        # 否则又是一个隐式差异（协议 §6.2）。
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean_t, std_t),
    ])
    return train_tf, eval_tf


# ---------------------------------------------------------------------------
# 4. 数据集加载
# ---------------------------------------------------------------------------
def load_cifar10(
    root: str | Path,
    train: bool,
    download: bool = False,
) -> Dataset:
    """加载 CIFAR-10。这是 torchvision 的薄封装。

    参数
    ----
    root : 数据根目录（协议：`data/`）。
    train : True 取训练集（50,000），False 取测试集（10,000）。
    download : 是否允许联网下载。默认 False —— 训练脚本不应**隐式**联网，
        这既是可复现性要求，也避免在无网络环境中挂死。

    返回
    ----
    torchvision 的 `CIFAR10` 数据集对象（尚未应用任何 transform）。
    """
    from torchvision.datasets import CIFAR10

    return CIFAR10(root=str(root), train=train, download=download)


def load_cifar10c(
    corruption_dir: str | Path,
    corruption: str,
    severity: int,
    seed: int = 0,
) -> Dataset:
    """加载 CIFAR-10-C 的某个 (腐蚀, severity) 条件。

    ⚠️ **本函数将在 T3 实现**，需要先完成：
        * 官方镜像的下载与 8 项校验（协议 §2.2.4 的 D1–D8）；
        * 自生成器的 Python 3 移植（官方代码是 Python 2 风格）。

    为什么现在留空而不是先写一个"能用的版本"：
        数据层的正确性无法用"跑通"来证明。若先写一个未经校验的加载器，
        后续所有指标都会建立在一个未经确认的数据上，
        而这类错误极难在结果阶段发现。

    抛出
    ------
    NotImplementedError
        目前总是抛出。计划在 T3 中实现。
    """
    raise NotImplementedError(
        "CIFAR-10-C 加载器将在 T3 实现（需先完成镜像校验与生成器移植，"
        "见 docs/experimental_protocol.md §2.2）。"
        f"（调用参数: dir={corruption_dir!r}, corruption={corruption!r}, "
        f"severity={severity!r}, seed={seed!r}）"
    )
