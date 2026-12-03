"""tests/test_data.py —— 数据划分、统计量与变换的单元测试

这批测试的重点不是"代码有没有报错"，而是**协议的泄漏约束是否真的成立**：

    * 划分是否真的互不相交、且覆盖全部样本？（协议 §3.1）
    * 分层是否真的保住了类别比例？
    * 评估变换是否真的不随机？（否则 val/test 会被增强，比较就不公平）
    * C1 的训练变换是否真的等于评估变换？（"完全无增强"的定义）
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torchvision import transforms

from src.data import (
    CIFAR10_CLASSES,
    CONDITIONS,
    CORRUPTION_NAMES,
    SplitSpec,
    build_transforms,
    compute_channel_stats,
    load_cifar10c,
    stratified_split_indices,
)


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
class TestConstants:
    def test_cifar10_has_ten_classes(self) -> None:
        assert len(CIFAR10_CLASSES) == 10

    def test_nineteen_corruptions(self) -> None:
        """CIFAR-10-C 有 19 种腐蚀（不是 ImageNet-C 的 15 种）。"""
        assert len(CORRUPTION_NAMES) == 19
        assert len(set(CORRUPTION_NAMES)) == 19, "腐蚀名有重复"

    def test_the_four_extra_corruptions_present(self) -> None:
        """CIFAR 版比 ImageNet 版多出的四种，必须在名单里。"""
        for name in ("speckle_noise", "gaussian_blur", "spatter", "saturate"):
            assert name in CORRUPTION_NAMES

    def test_four_conditions(self) -> None:
        assert CONDITIONS == ("c1_none", "c2_basic", "c3_mixup", "c4_augmix")


# ---------------------------------------------------------------------------
# 数据划分
# ---------------------------------------------------------------------------
class TestStratifiedSplit:
    @pytest.fixture()
    def labels(self) -> np.ndarray:
        """模拟 CIFAR-10 的标签分布：10 类 × 5000 个。"""
        return np.repeat(np.arange(10), 5000)

    def test_sizes(self, labels: np.ndarray) -> None:
        train_idx, val_idx = stratified_split_indices(labels, val_size=5000, seed=0)
        assert len(train_idx) == 45000
        assert len(val_idx) == 5000

    def test_disjoint_and_covering(self, labels: np.ndarray) -> None:
        """三条泄漏防护的第一条：划分必须互不相交且覆盖全部样本。"""
        train_idx, val_idx = stratified_split_indices(labels, val_size=5000, seed=0)
        assert np.intersect1d(train_idx, val_idx).size == 0
        assert np.union1d(train_idx, val_idx).size == labels.size
        assert sorted(np.concatenate([train_idx, val_idx]).tolist()) == list(range(labels.size))

    def test_stratified_balance(self, labels: np.ndarray) -> None:
        """每个类别在验证集中应恰好 500 个。"""
        _, val_idx = stratified_split_indices(labels, val_size=5000, seed=0)
        counts = np.bincount(labels[val_idx], minlength=10)
        assert counts.tolist() == [500] * 10

    def test_indices_are_sorted(self, labels: np.ndarray) -> None:
        train_idx, val_idx = stratified_split_indices(labels, val_size=5000, seed=0)
        assert np.all(np.diff(train_idx) > 0)
        assert np.all(np.diff(val_idx) > 0)

    def test_deterministic_for_same_seed(self, labels: np.ndarray) -> None:
        a = stratified_split_indices(labels, val_size=5000, seed=7)[1]
        b = stratified_split_indices(labels, val_size=5000, seed=7)[1]
        assert np.array_equal(a, b)

    def test_different_seed_differs(self, labels: np.ndarray) -> None:
        a = stratified_split_indices(labels, val_size=5000, seed=7)[1]
        b = stratified_split_indices(labels, val_size=5000, seed=8)[1]
        assert not np.array_equal(a, b)

    def test_uneven_val_size_distributes_remainder(self) -> None:
        """val_size 不是类别数整数倍时，余数应被分配到前几类，总数仍然精确。"""
        labels = np.repeat(np.arange(10), 100)
        _, val_idx = stratified_split_indices(labels, val_size=23, seed=0)
        assert len(val_idx) == 23
        counts = np.bincount(labels[val_idx], minlength=10)
        # 23 = 2*10 + 3 -> 前 3 类各 3 个，其余各 2 个
        assert counts.tolist() == [3, 3, 3, 2, 2, 2, 2, 2, 2, 2]

    def test_invalid_val_size_raises(self, labels: np.ndarray) -> None:
        with pytest.raises(ValueError):
            stratified_split_indices(labels, val_size=0, seed=0)
        with pytest.raises(ValueError):
            stratified_split_indices(labels, val_size=labels.size, seed=0)


class TestSplitSpec:
    def test_default_matches_protocol(self) -> None:
        spec = SplitSpec()
        assert spec.total_train == 50000
        assert spec.val_size == 5000
        assert spec.train_size == 45000

    def test_frozen(self) -> None:
        spec = SplitSpec()
        with pytest.raises(Exception):
            spec.val_size = 1000  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 归一化统计量
# ---------------------------------------------------------------------------
class TestChannelStats:
    def test_constant_image(self) -> None:
        images = np.full((4, 32, 32, 3), 128, dtype=np.uint8)
        stats = compute_channel_stats(images)
        assert stats["mean"][0] == pytest.approx(128 / 255)
        assert stats["std"][0] == pytest.approx(0.0, abs=1e-9)

    def test_known_two_value_distribution(self) -> None:
        """一半像素 0、一半 255 -> 均值 0.5、标准差 0.5。"""
        images = np.zeros((2, 32, 32, 3), dtype=np.uint8)
        images[:, :16, :, :] = 255
        stats = compute_channel_stats(images)
        assert stats["mean"][0] == pytest.approx(0.5)
        assert stats["std"][0] == pytest.approx(0.5)

    def test_per_channel_independence(self) -> None:
        images = np.zeros((1, 32, 32, 3), dtype=np.uint8)
        images[..., 0] = 0
        images[..., 1] = 128
        images[..., 2] = 255
        stats = compute_channel_stats(images)
        assert stats["mean"][0] == pytest.approx(0.0)
        assert stats["mean"][1] == pytest.approx(128 / 255)
        assert stats["mean"][2] == pytest.approx(1.0)

    def test_rejects_wrong_shape(self) -> None:
        with pytest.raises(ValueError, match=r"\(N, H, W, 3\)"):
            compute_channel_stats(np.zeros((4, 3, 32, 32), dtype=np.uint8))

    def test_rejects_wrong_dtype(self) -> None:
        with pytest.raises(ValueError, match="uint8"):
            compute_channel_stats(np.zeros((4, 32, 32, 3), dtype=np.float32))


# ---------------------------------------------------------------------------
# 变换
# ---------------------------------------------------------------------------
MEAN = [0.4914, 0.4822, 0.4465]
STD = [0.2470, 0.2435, 0.2616]


class TestTransforms:
    def test_c1_train_equals_eval(self) -> None:
        """"完全无增强"的定义：训练变换与评估变换是同一个对象。

        这是 C1 能被当作"无增强对照"的直接保证。
        """
        train_tf, eval_tf = build_transforms("c1_none", MEAN, STD)
        assert train_tf is eval_tf

    @pytest.mark.parametrize("condition", ["c2_basic", "c3_mixup", "c4_augmix"])
    def test_augmented_conditions_share_basic_augmentation(self, condition: str) -> None:
        """C2/C3/C4 的图像层面变换必须**完全相同**。

        因为 C3/C4 的差异在批次层面（协议 §6.1），
        若图像层面也不同，"C2 -> C3" 就同时改动了两个因素，比较失效。
        """
        train_tf, _ = build_transforms(condition, MEAN, STD)
        kinds = [type(t).__name__ for t in train_tf.transforms]
        assert kinds == ["RandomCrop", "RandomHorizontalFlip", "ToTensor", "Normalize"]

    def test_eval_transform_is_deterministic(self) -> None:
        """评估变换不能有随机性，否则 val/test 结果不可复现。"""
        _, eval_tf = build_transforms("c2_basic", MEAN, STD)
        image = torch.randint(0, 255, (32, 32, 3), dtype=torch.uint8).numpy()
        from PIL import Image

        pil = Image.fromarray(image.astype(np.uint8), mode="RGB")
        first = eval_tf(pil)
        second = eval_tf(pil)
        assert torch.equal(first, second)

    def test_output_shape_and_dtype(self) -> None:
        _, eval_tf = build_transforms("c1_none", MEAN, STD)
        from PIL import Image

        pil = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8), mode="RGB")
        tensor = eval_tf(pil)
        assert tensor.shape == (3, 32, 32)
        assert tensor.dtype == torch.float32

    def test_normalization_applied(self) -> None:
        """全 0 的图像经 Normalize 后应变成 -mean/std。"""
        _, eval_tf = build_transforms("c1_none", MEAN, STD)
        from PIL import Image

        pil = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8), mode="RGB")
        tensor = eval_tf(pil)
        expected = -torch.tensor(MEAN) / torch.tensor(STD)
        assert torch.allclose(tensor[:, 0, 0], expected, atol=1e-5)

    def test_unknown_condition_raises(self) -> None:
        with pytest.raises(ValueError, match="未知条件"):
            build_transforms("c5_nothing", MEAN, STD)

    def test_wrong_stats_length_raises(self) -> None:
        with pytest.raises(ValueError, match="3 个通道"):
            build_transforms("c1_none", [0.5, 0.5], [0.5, 0.5, 0.5])


class TestTransformSubset:
    """`TransformSubset` 是"同一份底层数据 + 不同 split 各用不同变换"的实现。

    它替代了 `torch.utils.data.Subset`，因为后者的变换绑定在数据集对象上，
    无法让 train / val / test 共用数据但使用不同的变换。
    """

    class FakeDataset:
        """最小可用的假数据集：返回 (tensor, label)，便于精确断言。"""

        def __init__(self, n: int = 10) -> None:
            self.images = [torch.full((3, 32, 32), float(i)) for i in range(n)]
            self.labels = [i % 3 for i in range(n)]

        def __len__(self) -> int:
            return len(self.images)

        def __getitem__(self, index: int):
            return self.images[index], self.labels[index]

    def test_length_matches_indices(self) -> None:
        from src.data import TransformSubset

        subset = TransformSubset(self.FakeDataset(), np.array([0, 2, 4]))
        assert len(subset) == 3

    def test_indexing_maps_to_underlying_indices(self) -> None:
        from src.data import TransformSubset

        subset = TransformSubset(self.FakeDataset(), np.array([5, 7]))
        image, label = subset[0]
        assert float(image[0, 0, 0]) == 5.0, "索引没有映射到底层数据集"
        assert label == 5 % 3

    def test_transform_is_applied(self) -> None:
        from src.data import TransformSubset

        subset = TransformSubset(self.FakeDataset(), np.array([1]), transform=lambda x: x * 2)
        image, _ = subset[0]
        assert float(image[0, 0, 0]) == 2.0

    def test_no_transform_returns_raw(self) -> None:
        from src.data import TransformSubset

        subset = TransformSubset(self.FakeDataset(), np.array([3]), transform=None)
        image, _ = subset[0]
        assert float(image[0, 0, 0]) == 3.0

    def test_two_subsets_share_data_but_differ_in_transform(self) -> None:
        """这正是协议要求的"数据相同、变换隔离"。"""
        from src.data import TransformSubset

        dataset = self.FakeDataset()
        indices = np.array([0, 1, 2])
        train_like = TransformSubset(dataset, indices, transform=lambda x: x + 100)
        eval_like = TransformSubset(dataset, indices, transform=lambda x: x + 0)

        assert float(train_like[0][0][0, 0, 0]) == 100.0
        assert float(eval_like[0][0][0, 0, 0]) == 0.0


# ---------------------------------------------------------------------------
# 未实现的接口必须显式失败
# ---------------------------------------------------------------------------
class TestNotYetImplemented:
    def test_cifar10c_loader_raises_with_pointer(self) -> None:
        """T3 之前，加载 CIFAR-10-C 必须抛错并指出该去哪看。

        故意让它失败，而不是返回一个"看起来能用"的占位对象——
        那会让未经校验的数据悄悄进入后续所有实验。
        """
        with pytest.raises(NotImplementedError, match="T3"):
            load_cifar10c("data/cifar10c_mirror", "fog", 3)
