"""src/models.py —— 网络定义

本项目只使用一种架构：**ResNet-18 的 CIFAR 变体**。

为什么必须是"CIFAR 变体"
------------------------
ResNet-18 在 ImageNet 与 CIFAR 上是两个不同的网络，只是名字相同：

    ┌──────────────┬───────────────────────┬────────────────────────┐
    │              │ ImageNet 版            │ CIFAR 变体（本项目）    │
    ├──────────────┼───────────────────────┼────────────────────────┤
    │ 首层卷积      │ 7×7, stride 2         │ 3×3, stride 1          │
    │ 首层后池化    │ 3×3 maxpool, stride 2 │ 无                     │
    │ 特征图尺寸    │ 56→28→14→7            │ 32→16→8→4              │
    │ 参数量        │ 11.69 M               │ 约 11.17 M             │
    └──────────────┴───────────────────────┴────────────────────────┘

用错版本的后果很隐蔽：代码能跑、训练能收敛，但准确率会明显偏低，
而且与文献数字无法比较。所以这里显式实现，不调用 torchvision 的
`resnet18(weights=None)` 再改结构——那样更容易出错且不易读。

为什么只用一种架构（协议 §4.1）
------------------------------
用户的研究问题是"不同增强策略"的对比。固定架构可以把有限的算力
（约 22.5 GPU·h）集中在**条件之间的公平比较**上。
代价是结论不能外推到其他架构，这一点已写入协议的 limitations。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    """ResNet 的基本残差块（两个 3×3 卷积 + 短路连接）。

    结构::

        x ──► conv3x3 ──► BN ──► ReLU ──► conv3x3 ──► BN ──► (+) ──► ReLU
        │                                                    ▲
        └──────────── downsample（可选）──────────────────────┘

    `downsample` 只在"通道数变化"或"空间尺寸减半"时使用，
    作用是让短路分支的输出形状与主分支一致，否则无法相加。
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()

        # bias=False：紧跟 BatchNorm，偏置会被 BN 的 β 吸收，属冗余参数
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3,
            stride=1, padding=1, bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.downsample = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.downsample(x)

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + identity
        return self.relu(out)


class ResNetCIFAR(nn.Module):
    """CIFAR 版 ResNet（3×3 首层卷积，无 maxpool）。

    参数
    ----
    num_classes : 分类数（CIFAR-10 为 10）。
    block : 残差块类型，默认 BasicBlock。
    layers : 每个 stage 的块数，ResNet-18 为 (2, 2, 2, 2)。
    width : 基础通道数，默认 64。WideResNet 类实验可通过调大它实现。
    """

    def __init__(
        self,
        num_classes: int = 10,
        block: type[BasicBlock] = BasicBlock,
        layers: tuple[int, int, int, int] = (2, 2, 2, 2),
        width: int = 64,
    ) -> None:
        super().__init__()
        self.in_channels = width

        # ---- 首层：CIFAR 专用的 3×3 卷积，不做下采样 ----
        self.conv1 = nn.Conv2d(3, width, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.relu = nn.ReLU(inplace=True)

        # ---- 四个 stage，空间尺寸 32→16→8→4 ----
        self.layer1 = self._make_layer(block, width, layers[0], stride=1)
        self.layer2 = self._make_layer(block, width * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(block, width * 4, layers[2], stride=2)
        self.layer4 = self._make_layer(block, width * 8, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(width * 8, num_classes)

        self._initialize_weights()

    def _make_layer(
        self,
        block: type[BasicBlock],
        out_channels: int,
        n_blocks: int,
        stride: int,
    ) -> nn.Sequential:
        blocks = [block(self.in_channels, out_channels, stride)]
        self.in_channels = out_channels
        for _ in range(n_blocks - 1):
            blocks.append(block(out_channels, out_channels, 1))
        return nn.Sequential(*blocks)

    def _initialize_weights(self) -> None:
        """Kaiming 初始化（PyTorch 默认），并显式写出以便写进文档。

        显式写出的目的是：让"初始化方式"成为可审查的代码，
        而不是藏在 `nn.Conv2d` 的默认实现里。四种实验条件共用同一套初始化。
        """
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向。输入 (B, 3, 32, 32)，输出 (B, num_classes) 的 logits。

        注意：返回的是 **logits 而不是 softmax 概率**。
        `nn.CrossEntropyLoss` 内部会做 log_softmax，若这里先 softmax 会重复归一化。
        """
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        return self.fc(out)


def build_resnet18_cifar(num_classes: int = 10) -> ResNetCIFAR:
    """构造 ResNet-18 的 CIFAR 变体。"""
    return ResNetCIFAR(num_classes=num_classes, layers=(2, 2, 2, 2))


def build_model(name: str, num_classes: int = 10) -> nn.Module:
    """按配置里的名字构造模型（工厂函数，供 `src/train.py` 调用）。

    参数
    ----
    name : 目前支持 "resnet18-cifar"。
    num_classes : 分类数。

    抛出
    ------
    ValueError
        未知模型名。这里刻意报错而不是静默回退到默认模型——
        静默回退会让"配置写错了"变成"结果不对"，极难排查。
    """
    registry = {
        "resnet18-cifar": build_resnet18_cifar,
    }
    if name not in registry:
        raise ValueError(f"未知模型 {name!r}；可用: {sorted(registry)}")
    return registry[name](num_classes=num_classes)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """统计参数量。

    >>> count_parameters(build_resnet18_cifar()) > 11_000_000
    True
    """
    params = model.parameters()
    if trainable_only:
        return sum(p.numel() for p in params if p.requires_grad)
    return sum(p.numel() for p in params)
