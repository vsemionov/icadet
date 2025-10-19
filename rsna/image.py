# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

from typing import Tuple, Literal

import numpy as np

import torch
import torch.nn.functional as F

import cv2

from .utils import DataType, to_torch


class ImageProcessor:
    def __init__(
            self,
            image_size: int,
            num_slices: int,
            image_interpolation: int = cv2.INTER_LINEAR,
            volume_interpolation: str = 'trilinear',
    ):
        self.image_size = image_size
        self.num_slices = num_slices
        self.image_interpolation = image_interpolation
        self.volume_interpolation = volume_interpolation

    def resize_image(self, image: np.ndarray, interpolation: int = None):
        size = (self.image_size, self.image_size)
        if image.shape != size[::-1]:
            interpolation = interpolation if interpolation is not None else self.image_interpolation
            image = cv2.resize(image, size, interpolation=interpolation)
        return image

    def resize_volume(self, volume: DataType, interpolation: str = None, align_corners=False):
        size = (self.image_size, self.image_size, self.num_slices)
        if volume.shape[1:] != size[::-1]:
            interpolation = interpolation or self.volume_interpolation
            is_numpy = isinstance(volume, np.ndarray)
            volume = to_torch(volume) if is_numpy else volume
            volume = volume.view((1,) + volume.shape)
            volume = F.interpolate(volume, size[::-1], mode=interpolation, align_corners=align_corners)
            volume = volume.view(volume.shape[1:])
            volume = volume.numpy() if is_numpy else volume
        return volume

    def split_volume(
            self,
            volume: DataType,
            value_clipping: list,
            value_masking: list,
            scale: tuple | None = (0, 1),
    ):
        nchannels = len(value_clipping)

        if nchannels > 1:
            if isinstance(volume, np.ndarray):
                volume = volume.repeat(nchannels, axis=0)
            else:
                volume = volume.repeat(nchannels, 1, 1, 1)

        for i in range(nchannels):
            self.minmax_scale(volume[i], value_clipping[i], value_masking[i], scale)

        return volume

    def minmax_scale(
            self,
            data: DataType,
            value_clipping: tuple[Literal['abs', 'pct'], tuple[float, float]] = None,
            value_masking: bool | str = False,
            scale: tuple[float, float] | None = (0, 1),
    ):
        if value_clipping is None and scale is None:
            return

        if value_clipping is None:
            start, end = data.min(), data.max()

        else:
            how, clip_range = value_clipping
            is_numpy = isinstance(data, np.ndarray)

            if how == 'abs':
                start, end = clip_range

            elif how == 'pct':
                if is_numpy:
                    start, end = np.percentile(data, clip_range).tolist()
                else:
                    clip_range = [v / 100 for v in clip_range]
                    clip_range = torch.tensor(clip_range, dtype=data.dtype, device=data.device)
                    start, end = data.quantile(clip_range)

            else:
                assert False

            if value_masking:
                neg_mask = (data < start) | (data >= end)
                data[neg_mask] = start
                if value_masking == 'max':
                    data[~neg_mask] = end

            else:
                if is_numpy:
                    np.clip(data, start, end, out=data)
                else:
                    data.clip_(start, end)

        if scale is not None:
            scale_start, scale_end = scale
            scale_diff = scale_end - scale_start
            diff = end - start

            if start != 0:
                data -= start
            if diff not in [0, scale_diff]:
                data /= diff / scale_diff
            if scale_start != 0:
                data += scale_start

    def zscore_scale(self, data: DataType, stats: Tuple[DataType, DataType] = None, correction: int = 1):
        is_numpy = isinstance(data, np.ndarray)
        nchannels = data.shape[0]
        if stats is None:
            if is_numpy:
                x = data.reshape(nchannels, -1)
                mean, std = x.mean(axis=1), x.std(axis=1, correction=correction)
            else:
                x = data.view(nchannels, -1)
                mean, std = torch.std_mean(x, dim=1, correction=correction)[::-1]

        else:
            mean, std = stats

        sub_mask = mean != 0
        div_mask = (std != 0) & (std != 1)

        shape = [nchannels] + [1] * (data.ndim - 1)
        if is_numpy:
            mean, std = mean.reshape(shape), std.reshape(shape)
        else:
            mean, std = mean.view(shape), std.view(shape)

        data[sub_mask] -= mean[sub_mask]
        data[div_mask] /= std[div_mask]
