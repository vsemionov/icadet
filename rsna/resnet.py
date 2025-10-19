# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

import operator
from functools import reduce

import torch
import torch.nn as nn


class ResNet(nn.Module):
    def __init__(
        self,
        ndim: int = 2,
        groups: int = 1,
        group_size: int = 3,
        planes_per_group: int = 64,
        layer_sizes: list[int] = (2, 2, 2, 2),
        norm_class: type[nn.Module] = None,
        out_shape: tuple[int, ...] = (1,),
        zero_init_residual: bool = False,
        dropout: float = 0,
    ):
        super().__init__()

        if ndim == 2:
            conv_class = nn.Conv2d
            norm_class = norm_class or nn.BatchNorm2d
            max_pool, avg_pool = nn.MaxPool2d, nn.AdaptiveAvgPool2d

        elif ndim == 3:
            conv_class = nn.Conv3d
            norm_class = norm_class or nn.BatchNorm3d
            max_pool, avg_pool = nn.MaxPool3d, nn.AdaptiveAvgPool3d

        else:
            raise NotImplementedError

        out_size = reduce(operator.mul, out_shape, 1)
        self.out_shape = tuple(out_shape)

        inplanes = groups * planes_per_group

        self.tail = nn.Sequential(
            conv_class(groups * group_size, inplanes, 7, stride=2, padding=3, groups=groups, bias=False),
            norm_class(inplanes, affine=True),
            nn.ReLU(inplace=True),
            max_pool(3, stride=2, padding=1),
        )

        layers = []
        for layer_idx, num_blocks in enumerate(layer_sizes):
            blocks = []
            for block_idx in range(num_blocks):
                downsample = layer_idx > 0 and block_idx == 0

                block = ResidualBlock(groups, inplanes, downsample, conv_class, norm_class)
                blocks.append(block)

                if downsample:
                    inplanes = inplanes * 2

            layer = nn.Sequential(*blocks)
            layers.append(layer)

        self.body = nn.Sequential(*layers)

        self.fltn = nn.Sequential(
            avg_pool(1),
            nn.Flatten(),
        )

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(inplanes, out_size),
        )

        self._init(conv_class, norm_class, zero_init_residual)

    def forward(self, x):
        y = self.tail(x)
        y = self.body(y)
        y = self.fltn(y)
        y = self.head(y)
        y = y.view((-1,) + self.out_shape)
        return y

    def _init(self, conv_class: type[nn.Module], norm_class: type[nn.Module], zero_init_residual: bool):
        for m in self.modules():
            if isinstance(m, conv_class):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, norm_class):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, ResidualBlock) and m.main[-1].weight is not None:
                    nn.init.constant_(m.main[-1].weight, 0)


class ResidualBlock(nn.Module):
    def __init__(
        self,
        groups: int,
        inplanes: int,
        downsample: bool,
        conv_class: type[nn.Module],
        norm_class: type[nn.Module],
    ):
        super().__init__()

        planes = (inplanes * 2) if downsample else inplanes
        stride = 2 if downsample else 1

        self.main = nn.Sequential(
            conv_class(inplanes, planes, 3, stride=stride, padding=1, groups=groups, bias=False),
            norm_class(planes, affine=True),
            nn.ReLU(inplace=True),

            conv_class(planes, planes, 3, padding=1, groups=groups, bias=False),
            norm_class(planes, affine=True),
        )

        if downsample:
            self.down = nn.Sequential(
                conv_class(inplanes, planes, 1, stride=2, groups=groups, bias=False),
                norm_class(planes, affine=True),
            )
        else:
            self.down = None

        self.actv = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor):
        skip = x
        y = self.main(x)
        if self.down is not None:
            skip = self.down(skip)
        y = y + skip
        y = self.actv(y)
        return y
