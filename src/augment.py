"""src/augment.py —— 批次级数据增强（MixUp，后续扩展 AugMix）

为什么单独一个模块
------------------
MixUp 与基础增强（随机裁剪、翻转）作用层次不同：

    * 基础增强在**单张图**上做，属于数据管线的 `__getitem__`（见 src/data.py）；
    * MixUp 在**整个 batch**上做，必须看到多个样本，只能在训练循环里施加。

因此它不属于 `src/data.py`，而属于训练流程的一部分。放在独立模块里，
是为了能脱离训练循环单独测试（见 tests/test_augment.py）。

MixUp 的数学形式（R16, Zhang et al., ICLR 2018）
-----------------------------------------------
给定一个 batch 的输入 $x \\in \\mathbb{R}^{B\\times 3\\times 32\\times 32}$ 与标签 $y \\in \\{1..C\\}^B$：

1. 采样混合系数
   $$\\lambda \\sim \\mathrm{Beta}(\\alpha, \\alpha)$$
2. 随机置换 batch 内的样本顺序，得到配对样本 $x_{\\pi(i)}, y_{\\pi(i)}$
3. 构造混合样本与软标签
   $$\\tilde{x}_i = \\lambda x_i + (1-\\lambda) x_{\\pi(i)},\\qquad
     \\tilde{y}_i = \\lambda\\,\\mathrm{onehot}(y_i) + (1-\\lambda)\\,\\mathrm{onehot}(y_{\\pi(i)})$$
4. 损失（等价于对软标签做交叉熵）
   $$\\mathcal{L} = \\frac{1}{B}\\sum_i \\Big[\\lambda\\,\\mathrm{CE}(f(\\tilde{x}_i), y_i)
                    + (1-\\lambda)\\,\\mathrm{CE}(f(\\tilde{x}_i), y_{\\pi(i)})\\Big]$$

为什么要这样做（Vicinal Risk Minimization）
------------------------------------------
标准训练最小化的是**经验风险**：只在训练点上有定义。
MixUp 改为在"邻近分布"上最小化——它假设**两个样本之间的线性插值仍然是合理的样本**，
从而要求模型在样本之间也表现线性。这等价于引入了一个很强的先验：
决策边界应当平滑，而不是绕着每个训练点绕圈。

$\\alpha$ 控制插值强度：$\\alpha \\to 0$ 时 $\\lambda$ 集中在 0/1（退化为普通训练）；
$\\alpha = 1$ 时 $\\lambda \\sim \\mathrm{Uniform}(0,1)$（最强混合）。

关于 $\\alpha = 1.0$ 的依据
--------------------------
不是凭记忆：官方实现
``facebookresearch/mixup-cifar10/train.py`` 第 39 行 `--alpha` 默认值即 `1.`，
第 122 行 `lam = np.random.beta(alpha, alpha)`，第 132 行
`mixed_x = lam * x + (1 - lam) * x[index, :]`。
本模块的实现与该参考实现一致。
"""

from __future__ import annotations

import numpy as np
import torch


def mixup_batch(
    images: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """对一个 batch 施加 MixUp。

    参数
    ----
    images : (B, C, H, W) 的输入张量（已在 GPU 上）。
    targets : (B,) 的整数标签张量。
    alpha : Beta 分布的两个参数。必须 > 0；alpha=1 即均匀分布。

    返回
    ----
    (mixed_images, targets_a, targets_b, lam)

    其中 `targets_a` 是原标签、`targets_b` 是置换后的配对标签，
    `lam` 是混合系数。损失按 §模块文档 的公式 4 计算。

    设计说明
    --------
    * 返回"两个标签 + 一个系数"而不是构造软标签矩阵，
      是因为对 C 类问题，`lam*CE(pred, y_a) + (1-lam)*CE(pred, y_b)`
      与"软标签 CE"在数学上完全等价，但省下一次 (B, C) 的内存分配，
      也与官方参考实现一致。
    * 用 `np.random.beta` 而非 torch 的分布采样：这样与官方实现逐位一致，
      且受 `seed_everything` 控制的 numpy 全局种子管理。

    抛出
    ------
    ValueError
        alpha <= 0，或 images 与 targets 的 batch 维不一致。

    >>> import torch
    >>> x = torch.randn(8, 3, 4, 4); y = torch.arange(8)
    >>> xm, ya, yb, lam = mixup_batch(x, y, alpha=1.0)
    >>> xm.shape, ya.shape, yb.shape
    (torch.Size([8, 3, 4, 4]), torch.Size([8]), torch.Size([8]))
    """
    if alpha <= 0:
        raise ValueError(f"alpha 必须为正数，收到 {alpha}")
    if images.shape[0] != targets.shape[0]:
        raise ValueError(
            f"images 与 targets 的 batch 维不一致：{images.shape[0]} vs {targets.shape[0]}"
        )

    lam = float(np.random.beta(alpha, alpha))

    batch_size = images.shape[0]
    # 与官方实现一致：用一个随机置换决定配对关系
    perm = torch.randperm(batch_size, device=images.device)

    mixed = lam * images + (1.0 - lam) * images[perm]
    return mixed, targets, targets[perm], lam


def mixup_loss(
    criterion: torch.nn.Module,
    logits: torch.Tensor,
    targets_a: torch.Tensor,
    targets_b: torch.Tensor,
    lam: float,
) -> torch.Tensor:
    """MixUp 的损失：两个交叉熵的加权和。

    $\\mathcal{L} = \\lambda\\,\\mathrm{CE}(\\hat{y}, y_a) + (1-\\lambda)\\,\\mathrm{CE}(\\hat{y}, y_b)$

    这是一个**无偏**估计：它等于对软标签
    $\\tilde{y} = \\lambda y_a + (1-\\lambda) y_b$ 做交叉熵。
    """
    return lam * criterion(logits, targets_a) + (1.0 - lam) * criterion(logits, targets_b)


def mixup_correct(logits: torch.Tensor, targets_a: torch.Tensor,
                  targets_b: torch.Tensor, lam: float) -> float:
    """MixUp 训练时的"正确数"统计，采用官方参考实现的口径：

    $\\text{correct} = \\lambda\\cdot\\mathbb{1}[\\hat{y}=y_a] + (1-\\lambda)\\cdot\\mathbb{1}[\\hat{y}=y_b]$

    为什么不能用普通准确率：混合样本没有唯一真标签。
    这个加权口径使 train_acc 的量级可与不做 MixUp 的条件横向比较，
    但它**不是**真实的分类准确率，只在同一指标族内部有意义。
    """
    predicted = logits.argmax(dim=1)
    correct_a = (predicted == targets_a).sum().item()
    correct_b = (predicted == targets_b).sum().item()
    return lam * correct_a + (1.0 - lam) * correct_b
