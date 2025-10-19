# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

import math

import numpy as np

import torch
import torchvision.transforms.v2.functional as TF

from .specs import MODALITY_NAMES


class IntensityTransform:
    def __init__(
            self,
            brightness_range: tuple[float, float] = (0.8, 1.2),
            contrast_range: tuple[float, float] = (0.8, 1.2),
            log_gamma_range: tuple[float, float] = (-0.2, 0.2),

            bias_field_first: bool = True,
            bias_field_order : int = 3,
            bias_field_range: tuple[float, float] | dict = (-0.2, 0.2),

            blur_sigma: float = 0,
            noise_sigma: float = 0,

            groupwise: bool = False,
            slicewise: bool = False,

            random_seed: int = None,
    ):
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.log_gamma_range = log_gamma_range

        self.bias_field_first = bias_field_first
        self.bias_field_order = bias_field_order
        self.bias_field_range = bias_field_range

        self.blur_sigma = blur_sigma
        self.noise_sigma = noise_sigma

        self.groupwise = groupwise
        self.slicewise = slicewise

        self._generator = np.random.RandomState(random_seed) if random_seed is not None else None

    def __call__(self, data: torch.Tensor, modality: int, metadata: dict):
        brightness = self.generator.uniform(*self.brightness_range)
        contrast = self.generator.uniform(*self.contrast_range)
        gamma = math.exp(self.generator.uniform(*self.log_gamma_range))

        blur_sigma = self.blur_sigma
        noise_sigma = self.noise_sigma

        if self.bias_field_first:
            data = self._bias_field(data, modality)

        shape = data.shape
        data = self._to_batch2d(data)
        if brightness != 1:
            data = TF.adjust_brightness(data, brightness)
        if contrast != 1:
            data = TF.adjust_contrast(data, contrast)
        if gamma != 1:
            data = TF.adjust_gamma(data, gamma)

        if not self.bias_field_first:
            data = self._restore(data, shape)
            data = self._bias_field(data, modality)
            data = self._to_batch2d(data)

        if blur_sigma != 0:
            kernel_size = 2 * math.ceil(3 * blur_sigma) + 1
            data = TF.gaussian_blur(data, kernel_size, blur_sigma)
        if noise_sigma != 0:
            data = TF.gaussian_noise(data, 0, noise_sigma)
        data = self._restore(data, shape)

        return data

    @property
    def generator(self):
        return self._generator if self._generator is not None else np.random

    def _to_batch2d(self, data: torch.Tensor):
        if data.ndim == 3:  # 2d
            channels, height, width = data.shape
            groups = 3 if self.groupwise else channels
            data = data.view(groups, channels // groups, height, width)
        elif data.ndim == 4:  # 3d
            channels, depth, height, width = data.shape
            data = data.view(1, channels, depth, height * width)
            if self.slicewise:
                data = data.transpose(0, 2)
        else:
            assert False
        return data

    def _restore(self, data: torch.Tensor, shape: torch.Size):
        if len(shape) == 4 and self.slicewise:
            data = data.transpose(0, 2)
        data = data.view(shape)
        return data

    def _bias_field(self, data: torch.Tensor, modality: int):
        # adapted from NiftyNet and TorchIO to use DHW-sized PyTorch tensors, plus optimizations and simplifications

        if isinstance(self.bias_field_range, dict):
            coef_range = self.bias_field_range.get(MODALITY_NAMES[modality], self.bias_field_range[None])
        else:
            coef_range = self.bias_field_range

        if tuple(coef_range) == (0, 0):
            return data

        order = self.bias_field_order
        rank = data.ndim - 1
        shape = data.shape[1:]
        ranges = [torch.linspace(-1, 1, n, device=data.device) for n in shape]
        grids = torch.meshgrid(*ranges, indexing='ij')
        bias_field = torch.zeros(shape, device=data.device)

        if rank == 3:
            Z, Y, X = grids
            fys = [Y**o for o in range(order + 1)]
            fzs = [Z**o for o in range(order + 1)]
            for x_order in range(order + 1):
                fx = X**x_order
                for y_order in range(order + 1 - x_order):
                    fy = fys[y_order]
                    fxy = fx * fy
                    for z_order in range(order + 1 - x_order - y_order):
                        coef = self.generator.uniform(*coef_range)
                        fz = fzs[z_order]
                        subfield = coef * fxy * fz
                        bias_field += subfield

        else:
            Y, X = grids
            fys = [Y**o for o in range(order + 1)]
            for x_order in range(order + 1):
                fx = X**x_order
                for y_order in range(order + 1 - x_order):
                    coef = self.generator.uniform(*coef_range)
                    fy = fys[y_order]
                    subfield = coef * fx * fy
                    bias_field += subfield

        bias_field = bias_field.exp()
        data *= bias_field
        data.clip_(0, 1)
        return data
