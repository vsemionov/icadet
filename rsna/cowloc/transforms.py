# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

import sys

import numpy as np

import cv2

from .. import boxes


class RandomAffine:
    def __init__(
            self,

            image_interpolation: int = cv2.INTER_LINEAR,
            border_mode: int = cv2.BORDER_CONSTANT,

            xflip_prob: float = 0.5,
            yflip_prob: float = 0,
            zflip_prob: float = 0,

            xscale_range: tuple[float, float] = (0.9, 1.1),
            yscale_range: tuple[float, float] = (0.9, 1.1),
            zscale_range: tuple[float, float] = (0.9, 1.1),

            xtranslate_range: tuple[float, float] = (-0.1, 0.1),
            ytranslate_range: tuple[float, float] = (-0.1, 0.1),
            ztranslate_range: tuple[float, float] = (-0.1, 0.1),

            random_seed: int = None,
    ):
        self.image_interpolation = image_interpolation
        self.border_mode = border_mode

        self.flip_prob = xflip_prob, yflip_prob, zflip_prob
        self.scale_range = xscale_range, yscale_range, zscale_range
        self.translate_range = xtranslate_range, ytranslate_range, ztranslate_range

        self._generator = np.random.RandomState(random_seed) if random_seed is not None else None

    def __call__(self, proj: np.ndarray, bbox: np.ndarray):
        image_size = proj.shape[1]
        assert image_size == proj.shape[2]
        size_minus_one = image_size - 1
        transform = np.eye(4)

        for axis in range(3):
            if self.generator.uniform() < self.flip_prob[axis]:
                transform[axis, axis] *= -1
                transform[axis, 3] += size_minus_one

            scale = self.generator.uniform(*self.scale_range[axis])
            if scale != 1:
                transform[axis] *= scale
                transform[axis, 3] += (1 - scale) * image_size / 2

            translate = self.generator.uniform(*self.translate_range[axis])
            if translate != 0:
                transform[axis, 3] += translate * image_size

        if bbox is not None:
            bbxxh = np.ones((4, 2))
            bbxxh[:3] = boxes.xw2xx(boxes.cw2xw(bbox * size_minus_one))  # match scale to the translation of flipping
            bbxxt = (transform @ bbxxh)[:3]
            bbxxt = bbxxt.clip(0, size_minus_one)
            bbcwt = boxes.xw2cw(boxes.xx2xw(bbxxt)) / size_minus_one
            bbcwt[:, 1] = np.abs(bbcwt[:, 1])  # fix negative widths after flipping
            bbox = bbcwt
            if (bbox[:, 1] == 0).any():
                print('Warning: target clipped out, transform too aggressive', file=sys.stderr)

        for axis in range(3):
            group_size = proj.shape[0] // 3
            channels = slice(axis * group_size, (axis + 1) * group_size)
            image = proj[channels].transpose(1, 2, 0)

            axes = [a for a in range(4) if a != 2 - axis]
            trans = transform[axes][:, axes]
            image = cv2.warpAffine(
                image,
                trans[:2],
                image.shape[:2][::-1],
                flags=self.image_interpolation,
                borderMode=self.border_mode,
            )
            proj[channels] = image.transpose(2, 0, 1)

        return bbox

    @property
    def generator(self):
        return self._generator if self._generator is not None else np.random
