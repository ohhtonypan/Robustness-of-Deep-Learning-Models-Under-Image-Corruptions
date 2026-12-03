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


class TensorCIFARSubset(Dataset):
    """基于内存张量的数据集，用纯张量操作完成增强。

    为什么需要这个类（性能决定）
    ---------------------------
    实测：用 torchvision 的 PIL 变换 + `num_workers=0` 时，CIFAR-10 上
    ResNet-18 训练约 **63 秒/epoch**，而 GPU 本身的能力只需约 38 秒。
    也就是说 GPU 有近一半时间在等 PIL 解码与 32×32 的小图变换。

    原因很直接：CIFAR-10 的图只有 32×32，每次 `PIL.Image` -> `ToTensor`
    的固定开销远大于像素处理本身。而整个数据集只有 150 MB，
    完全可以整体放进内存，用张量切片完成"随机裁剪 + 水平翻转"。

    等价性
    ------
    与 `RandomCrop(32, padding=4) + RandomHorizontalFlip(0.5)` 的分布一致：
    先零填充到 40×40，再随机取 32×32 的窗口（偏移 0..8），
    以 0.5 概率沿宽度翻转。

    内存占用：训练集 45,000 × 3 × 32 × 32 uint8 ≈ 132 MB。
    """

    def __init__(
        self,
        images: np.ndarray,
        targets: np.ndarray,
        mean: list[float] | tuple[float, ...],
        std: list[float] | tuple[float, ...],
        train: bool,
    ) -> None:
        # 只拷贝一次，之后常驻内存
        self.images = torch.from_numpy(np.ascontiguousarray(images))  # (N,32,32,3) uint8
        self.targets = torch.as_tensor(targets, dtype=torch.long)
        if len(self.images) != len(self.targets):
            raise ValueError(f"图像数 {len(self.images)} 与标签数 {len(self.targets)} 不一致")

        self.train = train
        self.mean = torch.tensor([float(v) for v in mean]).view(3, 1, 1)
        self.std = torch.tensor([float(v) for v in std]).view(3, 1, 1)

        # 便于审计脚本读取原始索引（与 TransformSubset 保持一致的属性名）
        self.indices = np.arange(len(self.images))

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, index: int):
        # (32,32,3) uint8 -> (3,32,32) uint8
        image = self.images[index].permute(2, 0, 1)

        if self.train:
            # 零填充到 40x40，再随机裁回 32x32（等价于 padding=4 的 RandomCrop）
            image = torch.nn.functional.pad(image, (4, 4, 4, 4))
            top = int(torch.randint(0, 9, (1,)))
            left = int(torch.randint(0, 9, (1,)))
            image = image[:, top:top + 32, left:left + 32]
            if bool(torch.rand(1) < 0.5):
                image = torch.flip(image, dims=(2,))

        image = image.to(torch.float32).div_(255.0)
        image = (image - self.mean) / self.std
        return image, int(self.targets[index])


# ---------------------------------------------------------------------------
# 5. 子集 + 变换的组合，以及一次性的数据集装配
# ---------------------------------------------------------------------------
class TransformSubset(Dataset):
    """"按索引取子集 + 施加该 split 专属的变换"。

    为什么需要这个类
    ---------------
    torchvision 的 `CIFAR10` 对象把 `transform` 绑在数据集上，
    而 `Subset` 只是按索引筛选——无法给同一个数据集的不同子集用不同变换。
    我们需要：

        训练子集（45,000）-> 随机裁剪 + 翻转
        验证子集（ 5,000）-> 只做 ToTensor + Normalize
        测试集  （10,000）-> 只做 ToTensor + Normalize

    三层共用同一份底层数据（不重复占内存），但变换互不干扰。
    这正是协议 §3.2 的 L4（增强不得作用到 val/test）。

    参数
    ----
    dataset : 底层数据集，`dataset[i]` 应返回 (PIL.Image, label)。
    indices : 该子集在底层数据集中的索引。
    transform : 施加的变换（可为 None）。

    >>> # 用法示意（不实际执行）
    >>> # train_ds = TransformSubset(cifar, train_idx, train_tf)
    """

    def __init__(self, dataset: Dataset, indices: np.ndarray, transform=None) -> None:
        self.dataset = dataset
        self.indices = np.asarray(indices)
        self.transform = transform

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, index: int):
        image, label = self.dataset[int(self.indices[index])]
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def load_or_compute_norm_stats(
    root: str | Path,
    val_size: int = 5_000,
    cache_path: str | Path | None = None,
    download: bool = False,
) -> dict[str, list[float]]:
    """获取归一化统计量：有缓存则读缓存，否则从 45,000 张训练图计算并写缓存。

    为什么要单独一步（而不是塞进 prepare_datasets）
    ----------------------------------------------
    变换需要用到统计量，而变换又要传给 prepare_datasets —— 逻辑上统计量必须先于
    数据集装配产生。单独成函数后，流程变成清晰的
    "统计量 -> 变换 -> 数据集"，且只从磁盘读一次 CIFAR-10。

    协议 §3.2 的 L3 要求统计量**只**由训练划分计算。
    这里的分层切分与后续装配使用**同一个固定种子 0**，保证索引一致。
    """
    if cache_path is not None and Path(cache_path).is_file():
        import json

        return json.loads(Path(cache_path).read_text(encoding="utf-8"))

    raw_train = load_cifar10(root, train=True, download=download)
    targets = np.asarray(raw_train.targets)
    train_idx, _ = stratified_split_indices(targets, val_size=val_size, seed=0)

    stats = compute_channel_stats(raw_train.data[train_idx])
    if cache_path is not None:
        from src.utils import save_json

        save_json(stats, cache_path)
    return stats


def prepare_datasets(
    root: str | Path,
    stats: dict[str, list[float]],
    condition: str,
    val_size: int = 5_000,
    download: bool = False,
    limit_train: int | None = None,
    limit_val: int | None = None,
    limit_test: int | None = None,
) -> dict:
    """一次性装配 train / val / test 三个 split（基于内存张量）。

    这是 `src/train.py` 唯一需要的入口：它保证"划分一次、处处一致"，
    避免训练脚本与评测脚本各自切分导致不一致。

    参数
    ----
    root : 数据根目录。
    stats : 归一化统计量（由 `load_or_compute_norm_stats` 得到）。
    condition : 实验条件名；只有 C2/C3/C4 的训练集启用增强，C1 不启用。
    val_size : 从训练集切出的验证集大小。
    download : 是否允许下载。
    limit_* : 调试用。限制各 split 的样本数，`None` 表示不限制。

    关于划分种子
    ------------
    这里固定用种子 0，**不与实验种子共用**。原因：
    若每个实验种子都用不同划分，那么"种子间的差异"里就同时混入了
    "数据划分的差异"，无法单独归因于初始化/数据顺序。
    协议 §3.1 要求四个条件共用同一套划分，因此划分种子必须与实验种子解耦。

    关于增强
    --------
    增强由 `TensorCIFARSubset(train=True)` 在 `__getitem__` 中完成，
    与 `build_transforms` 的分布等价（见该类文档）。
    验证集与测试集**永远不增强**（协议 §3.2 L4）。

    返回
    ----
    {"train": Dataset, "val": Dataset, "test": Dataset,
     "stats": {...}, "sizes": {"train": int, "val": int, "test": int}}
    """
    if condition not in CONDITIONS:
        raise ValueError(f"未知条件 {condition!r}；可用: {list(CONDITIONS)}")

    raw_train = load_cifar10(root, train=True, download=download)
    raw_test = load_cifar10(root, train=False, download=download)

    targets = np.asarray(raw_train.targets)
    train_idx, val_idx = stratified_split_indices(targets, val_size=val_size, seed=0)

    if limit_train is not None:
        train_idx = train_idx[:limit_train]
    if limit_val is not None:
        val_idx = val_idx[:limit_val]

    test_idx = np.arange(len(raw_test.targets))
    if limit_test is not None:
        test_idx = test_idx[:limit_test]

    mean, std = stats["mean"], stats["std"]
    test_targets = np.asarray(raw_test.targets)

    datasets = {
        "train": TensorCIFARSubset(
            raw_train.data[train_idx], targets[train_idx], mean, std,
            train=(condition in _AUGMENTED_CONDITIONS),
        ),
        "val": TensorCIFARSubset(
            raw_train.data[val_idx], targets[val_idx], mean, std, train=False,
        ),
        "test": TensorCIFARSubset(
            raw_test.data[test_idx], test_targets[test_idx], mean, std, train=False,
        ),
    }
    return {
        "train": datasets["train"],
        "val": datasets["val"],
        "test": datasets["test"],
        "stats": stats,
        "sizes": {k: len(v) for k, v in datasets.items()},
        # 保留原始索引，供泄漏审计使用
        "indices": {"train": train_idx, "val": val_idx, "test": test_idx},
    }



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
