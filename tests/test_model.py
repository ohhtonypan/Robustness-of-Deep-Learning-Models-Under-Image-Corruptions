"""tests/test_model.py —— 网络定义的单元测试

这些测试回答的是"模型是不是我以为的那个模型"，而不是"模型好不好"：

    * 参数量是否等于 CIFAR 版 ResNet-18 的已知值（11,173,962）？
      ——这是区分"CIFAR 变体"与"ImageNet 版"的最直接证据；
    * 输入输出形状对不对？返回的是 logits 还是概率？
    * 同一种子下初始化是否可复现？
    * 配置里写错模型名时，是否**立刻报错**而不是静默回退？
"""

from __future__ import annotations

import pytest
import torch

from src.models import (
    BasicBlock,
    ResNetCIFAR,
    build_model,
    build_resnet18_cifar,
    count_parameters,
)

# CIFAR 版 ResNet-18 的参考参数量（本项目实测，见 ENVIRONMENT/开发日志）
CIFAR_RESNET18_PARAMS = 11_173_962


class TestArchitecture:
    def test_parameter_count_matches_cifar_variant(self) -> None:
        """参数量是"用了 CIFAR 变体而不是 ImageNet 版"最硬的证据。

        ImageNet 版 ResNet-18 是 11,689,512 参数（最后 FC 为 512->1000），
        CIFAR 版是 11,173,962（FC 为 512->10）。两者差 515,550。
        写死这个数字，是为了让任何结构性改动都会立刻被测试发现。
        """
        model = build_resnet18_cifar(num_classes=10)
        assert count_parameters(model) == CIFAR_RESNET18_PARAMS

    def test_forward_output_shape(self) -> None:
        model = build_resnet18_cifar(num_classes=10)
        model.eval()
        with torch.no_grad():
            out = model(torch.randn(4, 3, 32, 32))
        assert out.shape == (4, 10)

    def test_output_is_logits_not_probabilities(self) -> None:
        """返回的应当是 logits：不保证非负、不要求和为 1。

        如果这里失败（出现全正且和为 1 的输出），说明有人误加了 softmax，
        而 `CrossEntropyLoss` 内部还会再做一次 log_softmax，导致双重归一化。
        """
        model = build_resnet18_cifar(num_classes=10)
        model.eval()
        with torch.no_grad():
            out = model(torch.randn(8, 3, 32, 32))
        assert not torch.all(out >= 0), "输出全为非负，疑似被 softmax 过"
        sums = out.sum(dim=1)
        assert not torch.allclose(sums, torch.ones_like(sums), atol=1e-3)

    def test_no_nan_or_inf(self) -> None:
        model = build_resnet18_cifar()
        model.eval()
        with torch.no_grad():
            out = model(torch.randn(2, 3, 32, 32))
        assert torch.isfinite(out).all()

    def test_batchnorm_layer_count(self) -> None:
        """CIFAR ResNet-18 有 20 个 BatchNorm2d：

        1（首层）+ 4 个 stage × 2 块 × 2 个 BN = 1 + 16 = 17，
        再加上 3 个 downsample 分支各自的 BN = 20。
        """
        model = build_resnet18_cifar()
        n_bn = sum(1 for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d))
        assert n_bn == 20

    def test_spatial_resolution_per_stage(self) -> None:
        """验证 32 -> 16 -> 8 -> 4 的下采样位置正确（CIFAR 变体的关键结构）。"""
        model = build_resnet18_cifar().eval()
        with torch.no_grad():
            x = model.relu(model.bn1(model.conv1(torch.randn(1, 3, 32, 32))))
            assert x.shape[-2:] == (32, 32)
            x = model.layer1(x)
            assert x.shape[-2:] == (32, 32)
            x = model.layer2(x)
            assert x.shape[-2:] == (16, 16)
            x = model.layer3(x)
            assert x.shape[-2:] == (8, 8)
            x = model.layer4(x)
            assert x.shape[-2:] == (4, 4)

    def test_num_classes_respected(self) -> None:
        model = build_resnet18_cifar(num_classes=100).eval()
        with torch.no_grad():
            out = model(torch.randn(2, 3, 32, 32))
        assert out.shape == (2, 100)


class TestReproducibleInit:
    def test_same_seed_gives_identical_weights(self) -> None:
        """同一个 torch 种子下构造两次，权重应当逐元素相同。

        这是"训练可复现"的必要条件：如果初始化都不一致，
        后面的种子控制就没有意义。
        """
        torch.manual_seed(1234)
        first = build_resnet18_cifar()
        torch.manual_seed(1234)
        second = build_resnet18_cifar()

        for (name_a, pa), (name_b, pb) in zip(
            first.state_dict().items(), second.state_dict().items()
        ):
            assert name_a == name_b
            assert torch.equal(pa, pb), f"参数 {name_a} 在两个模型间不一致"

    def test_different_seed_gives_different_weights(self) -> None:
        torch.manual_seed(1)
        first = build_resnet18_cifar()
        torch.manual_seed(2)
        second = build_resnet18_cifar()
        a = first.conv1.weight.detach()
        b = second.conv1.weight.detach()
        assert not torch.equal(a, b)


class TestFactory:
    def test_build_model_known_name(self) -> None:
        model = build_model("resnet18-cifar", num_classes=10)
        assert isinstance(model, ResNetCIFAR)

    def test_unknown_name_raises(self) -> None:
        """配置里写错模型名时必须立刻失败，而不是回退到默认模型。

        静默回退会把"配置错误"变成"结果不对"，是极难排查的一类 bug。
        """
        with pytest.raises(ValueError, match="未知模型"):
            build_model("resnet50-imagenet")

    def test_count_parameters_trainable_only(self) -> None:
        model = build_resnet18_cifar()
        for param in model.fc.parameters():
            param.requires_grad = False
        assert count_parameters(model) < CIFAR_RESNET18_PARAMS
        assert count_parameters(model, trainable_only=False) == CIFAR_RESNET18_PARAMS


class TestBasicBlock:
    def test_identity_shortcut_when_shapes_match(self) -> None:
        block = BasicBlock(64, 64, stride=1)
        assert isinstance(block.downsample, torch.nn.Identity)

    def test_projection_shortcut_when_channels_change(self) -> None:
        block = BasicBlock(64, 128, stride=2)
        assert not isinstance(block.downsample, torch.nn.Identity)

    def test_forward_preserves_expected_shape(self) -> None:
        block = BasicBlock(64, 128, stride=2).eval()
        with torch.no_grad():
            out = block(torch.randn(2, 64, 16, 16))
        assert out.shape == (2, 128, 8, 8)
