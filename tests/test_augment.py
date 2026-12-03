"""tests/test_augment.py —— MixUp 的单元测试

MixUp 的数学很小，但实现上有三个容易错的点，这里逐个测：

    1. 混合的**方向**：`lam*x + (1-lam)*x[perm]`，不是反过来；
    2. 标签的**配对关系**：混合后第 i 个样本的第二个标签必须是 `y[perm[i]]`
       （如果先混合再置换标签，就会把配对关系弄错，而且错得很隐蔽）；
    3. `lam` 的**边界**：lam=1 时必须完全等于原图，lam=0 时必须完全等于置换图。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.augment import mixup_batch, mixup_correct, mixup_loss


def fixed_lam(monkeypatch, value: float) -> None:
    """把 `np.random.beta` 固定为指定值，便于做确定性的边界测试。"""
    monkeypatch.setattr("src.augment.np.random.beta", lambda a, b: value)


class TestMixupBatch:
    def test_shapes_preserved(self) -> None:
        images = torch.randn(8, 3, 4, 4)
        targets = torch.arange(8)
        mixed, ta, tb, lam = mixup_batch(images, targets, alpha=1.0)
        assert mixed.shape == images.shape
        assert ta.shape == targets.shape
        assert tb.shape == targets.shape
        assert 0.0 <= lam <= 1.0

    def test_lam_one_returns_original(self, monkeypatch) -> None:
        fixed_lam(monkeypatch, 1.0)
        images = torch.randn(8, 3, 4, 4)
        targets = torch.arange(8)
        mixed, ta, tb, lam = mixup_batch(images, targets, alpha=1.0)
        assert lam == pytest.approx(1.0)
        assert torch.allclose(mixed, images), "lam=1 时混合结果应等于原图"

    def test_lam_zero_returns_permuted(self, monkeypatch) -> None:
        fixed_lam(monkeypatch, 0.0)
        images = torch.randn(8, 3, 4, 4)
        targets = torch.arange(8)
        mixed, ta, tb, lam = mixup_batch(images, targets, alpha=1.0)
        assert lam == pytest.approx(0.0)
        # 混合结果应等于"被置换后的图"：样本 i 的内容来自 perm[i]
        for i in range(8):
            assert torch.allclose(mixed[i], images[tb[i].item()])

    def test_labels_are_consistently_paired(self) -> None:
        """混合后的第 i 个样本由 images[i] 与 images[perm[i]] 组成，
        因此第二个标签必须是 targets[perm[i]]（即返回的 targets_b[i]）。

        构造技巧：令"图像值 == 标签值 == 索引"，这样就可以从混合结果里
        反解出配对样本的索引，再与 targets_b 对照——若标签置换与图像置换
        用了不同的置换，这条测试会立刻失败。
        """
        n = 8
        # 每个样本所有像素值都等于它的索引，便于精确反解
        values = (
            torch.arange(n, dtype=torch.float32)
            .view(n, 1, 1, 1)
            .expand(n, 3, 2, 1)
            .clone()
        )
        targets = torch.arange(n)

        mixed, _, tb, lam = mixup_batch(values, targets, alpha=1.0)
        if lam in (0.0, 1.0):
            pytest.skip("lam 恰好落在边界，无法反解")

        for i in range(n):
            reconstructed = (mixed[i, 0, 0, 0].item() - lam * i) / (1 - lam)
            assert reconstructed == pytest.approx(float(tb[i]), rel=1e-4, abs=1e-4)

    def test_targets_a_is_original_order(self) -> None:
        images = torch.randn(8, 3, 4, 4)
        targets = torch.arange(8)
        _, ta, _, _ = mixup_batch(images, targets, alpha=1.0)
        assert torch.equal(ta, targets)

    def test_rejects_nonpositive_alpha(self) -> None:
        with pytest.raises(ValueError, match="alpha"):
            mixup_batch(torch.randn(4, 3, 4, 4), torch.arange(4), alpha=0.0)
        with pytest.raises(ValueError, match="alpha"):
            mixup_batch(torch.randn(4, 3, 4, 4), torch.arange(4), alpha=-1.0)

    def test_rejects_batch_size_mismatch(self) -> None:
        with pytest.raises(ValueError, match="batch 维不一致"):
            mixup_batch(torch.randn(4, 3, 4, 4), torch.arange(5), alpha=1.0)

    def test_reproducible_under_numpy_seed(self) -> None:
        images = torch.randn(8, 3, 4, 4)
        targets = torch.arange(8)

        np.random.seed(123)
        torch.manual_seed(123)
        a = mixup_batch(images, targets, alpha=1.0)

        np.random.seed(123)
        torch.manual_seed(123)
        b = mixup_batch(images, targets, alpha=1.0)

        assert a[3] == pytest.approx(b[3]), "同一 numpy 种子下 lam 应一致"
        assert torch.equal(a[0], b[0]), "同一 torch 种子下置换应一致"


class TestMixupLoss:
    def setup_method(self) -> None:
        self.criterion = nn.CrossEntropyLoss()
        torch.manual_seed(0)
        self.logits = torch.randn(6, 5)
        self.a = torch.tensor([0, 1, 2, 3, 4, 0])
        self.b = torch.tensor([3, 3, 1, 0, 2, 4])

    def test_lam_one_equals_plain_ce(self) -> None:
        loss = mixup_loss(self.criterion, self.logits, self.a, self.b, lam=1.0)
        assert loss.item() == pytest.approx(self.criterion(self.logits, self.a).item(), rel=1e-6)

    def test_lam_zero_equals_ce_on_partner(self) -> None:
        loss = mixup_loss(self.criterion, self.logits, self.a, self.b, lam=0.0)
        assert loss.item() == pytest.approx(self.criterion(self.logits, self.b).item(), rel=1e-6)

    def test_equals_soft_label_cross_entropy(self) -> None:
        """lam*CE(ya) + (1-lam)*CE(yb) 必须等于对软标签的一次交叉熵。

        软标签: y~ = lam*onehot(ya) + (1-lam)*onehot(yb)
        """
        lam = 0.37
        combined = mixup_loss(self.criterion, self.logits, self.a, self.b, lam)

        n_classes = self.logits.shape[1]
        soft = torch.zeros_like(self.logits)
        soft[torch.arange(len(self.a)), self.a] += lam
        soft[torch.arange(len(self.b)), self.b] += (1 - lam)
        manual = -(soft * torch.log_softmax(self.logits, dim=1)).sum(dim=1).mean()

        assert combined.item() == pytest.approx(manual.item(), rel=1e-6)

    def test_is_convex_combination(self) -> None:
        """损失应落在两个纯 CE 之间（因为 CE 对其标签是线性的）。"""
        loss_a = self.criterion(self.logits, self.a).item()
        loss_b = self.criterion(self.logits, self.b).item()
        loss = mixup_loss(self.criterion, self.logits, self.a, self.b, lam=0.3).item()
        assert min(loss_a, loss_b) - 1e-6 <= loss <= max(loss_a, loss_b) + 1e-6


class TestMixupCorrect:
    def test_lam_one_counts_only_a(self) -> None:
        logits = torch.tensor([[5.0, 0.0], [0.0, 5.0], [5.0, 0.0]])  # 预测 0,1,0
        a = torch.tensor([0, 0, 0])
        b = torch.tensor([1, 1, 1])
        # lam=1: 只看 a -> 第 0、2 个预测 0 正确 => 2
        assert mixup_correct(logits, a, b, lam=1.0) == pytest.approx(2.0)

    def test_lam_zero_counts_only_b(self) -> None:
        logits = torch.tensor([[5.0, 0.0], [0.0, 5.0], [5.0, 0.0]])
        a = torch.tensor([0, 0, 0])
        b = torch.tensor([1, 1, 1])
        # lam=0: 只看 b -> 第 1 个预测 1 正确 => 1
        assert mixup_correct(logits, a, b, lam=0.0) == pytest.approx(1.0)

    def test_half_is_midpoint(self) -> None:
        logits = torch.tensor([[5.0, 0.0], [0.0, 5.0]])
        a = torch.tensor([0, 0])   # 预测 0 正确、预测 1 错误 -> 1
        b = torch.tensor([1, 1])   # 预测 0 错误、预测 1 正确 -> 1
        assert mixup_correct(logits, a, b, lam=0.5) == pytest.approx(1.0)
