"""Frame-MobileNetV3 backbone adapted from EfficientSED.

Upstream: https://github.com/theMoro/efficientsed
Pinned source commit: e3449bfd1f4922b81d82410ed842653f462bfca8
License: MIT; see LICENSE in this directory.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import Callable

import torch
from torch import Tensor, nn
from torchvision.ops.misc import Conv2dNormActivation


def make_divisible(value: float, divisor: int = 8) -> int:
    new_value = max(divisor, int(value + divisor / 2) // divisor * divisor)
    return new_value + divisor if new_value < 0.9 * value else new_value


def out_size(size: int, padding: int, dilation: int, kernel: int, stride: int) -> int:
    return math.floor((size + 2 * padding - dilation * (kernel - 1) - 1) / stride + 1)


class SqueezeExcitation(nn.Module):
    def __init__(self, input_dim: int, squeeze_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, squeeze_dim)
        self.fc2 = nn.Linear(squeeze_dim, input_dim)

    def forward(self, x: Tensor) -> Tensor:
        scale = x.mean((2, 3), keepdim=False)
        scale = torch.relu(self.fc1(scale))
        scale = torch.sigmoid(self.fc2(scale)).unsqueeze(-1).unsqueeze(-1)
        return scale * x


class ConcurrentSEBlock(nn.Module):
    """Single channel-SE branch, retaining upstream parameter names."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.conc_se_layers = nn.ModuleList(
            [SqueezeExcitation(input_dim, make_divisible(input_dim // 4))]
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.conc_se_layers[0](x)


@dataclass
class BlockConfig:
    input_channels: int
    kernel: int
    expanded_channels: int
    out_channels: int
    use_se: bool
    activation: str
    stride: tuple[int, int]
    dilation: tuple[int, int]
    width_mult: float
    f_dim: int = 0
    t_dim: int = 0

    def __post_init__(self) -> None:
        self.input_channels = make_divisible(self.input_channels * self.width_mult)
        self.expanded_channels = make_divisible(self.expanded_channels * self.width_mult)
        self.out_channels = make_divisible(self.out_channels * self.width_mult)


class InvertedResidual(nn.Module):
    def __init__(self, cfg: BlockConfig, norm_layer: Callable[..., nn.Module]) -> None:
        super().__init__()
        activation = nn.Hardswish if cfg.activation == "HS" else nn.ReLU
        layers: list[nn.Module] = []
        if cfg.expanded_channels != cfg.input_channels:
            layers.append(
                Conv2dNormActivation(
                    cfg.input_channels,
                    cfg.expanded_channels,
                    kernel_size=1,
                    norm_layer=norm_layer,
                    activation_layer=activation,
                )
            )
        layers.append(
            Conv2dNormActivation(
                cfg.expanded_channels,
                cfg.expanded_channels,
                kernel_size=cfg.kernel,
                stride=cfg.stride,
                dilation=cfg.dilation,
                groups=cfg.expanded_channels,
                norm_layer=norm_layer,
                activation_layer=activation,
            )
        )
        if cfg.use_se:
            layers.append(ConcurrentSEBlock(cfg.expanded_channels))
        layers.append(
            Conv2dNormActivation(
                cfg.expanded_channels,
                cfg.out_channels,
                kernel_size=1,
                norm_layer=norm_layer,
                activation_layer=None,
            )
        )
        self.block = nn.Sequential(*layers)
        self.residual = cfg.stride == (1, 1) and cfg.input_channels == cfg.out_channels

    def forward(self, x: Tensor) -> Tensor:
        y = self.block(x)
        return y + x if self.residual else y


class FrameMobileNet(nn.Module):
    """MobileNetV3 that returns a 40 ms sequence instead of clip logits."""

    def __init__(self, width_mult: float = 0.6) -> None:
        super().__init__()
        specs = [
            (16, 3, 16, 16, False, "RE", (1, 1)),
            (16, 3, 64, 24, False, "RE", (2, 2)),
            (24, 3, 72, 24, False, "RE", (2, 1)),
            (24, 5, 72, 40, True, "RE", (1, 1)),
            (40, 5, 120, 40, True, "RE", (1, 1)),
            (40, 5, 120, 40, True, "RE", (2, 1)),
            (40, 3, 240, 80, False, "HS", (1, 1)),
            (80, 3, 200, 80, False, "HS", (2, 1)),
            (80, 3, 184, 80, False, "HS", (1, 1)),
            (80, 3, 184, 80, False, "HS", (1, 1)),
            (80, 3, 480, 112, True, "HS", (2, 1)),
            (112, 3, 672, 112, True, "HS", (1, 1)),
            (112, 5, 672, 160, True, "HS", (1, 1)),
            (160, 5, 960, 160, True, "HS", (1, 1)),
            (160, 5, 960, 160, True, "HS", (2, 1)),
        ]
        norm = partial(nn.BatchNorm2d, eps=0.001, momentum=0.01)
        configs = [BlockConfig(*spec, (1, 1), width_mult) for spec in specs]
        first_channels = configs[0].input_channels
        layers: list[nn.Module] = [
            Conv2dNormActivation(
                1,
                first_channels,
                kernel_size=3,
                stride=2,
                norm_layer=norm,
                activation_layer=nn.Hardswish,
            )
        ]
        layers.extend(InvertedResidual(cfg, norm) for cfg in configs)
        last_channels = 6 * configs[-1].out_channels
        layers.append(
            Conv2dNormActivation(
                configs[-1].out_channels,
                last_channels,
                kernel_size=1,
                norm_layer=norm,
                activation_layer=nn.Hardswish,
            )
        )
        self.features = nn.Sequential(*layers)
        self.output_dim = last_channels

    def forward(self, x: Tensor) -> Tensor:
        # x: batch x 1 x 128 mel bands x time
        x = self.features(x)
        if x.shape[2] != 1:
            raise RuntimeError(f"Expected collapsed mel dimension, got {tuple(x.shape)}")
        return x.squeeze(2).permute(0, 2, 1)


def make_fmn06() -> FrameMobileNet:
    return FrameMobileNet(width_mult=0.6)
