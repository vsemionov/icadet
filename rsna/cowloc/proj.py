# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

import numpy as np

from ..image import ImageProcessor


class VolumeProjector:
    GROUP_SIZE = 3

    def __init__(self, processor: ImageProcessor):
        self.processor = processor

    def project(
            self,
            volume: np.ndarray,
            channels: list[int],
            minmax: bool = True,
            value_clipping: list = None,
    ):
        processor = self.processor
        assert processor.image_size == processor.num_slices

        proj = np.empty((9, processor.image_size, processor.image_size), dtype=volume.dtype)

        # group 0 (yx)
        volume[channels[0]].mean(axis=0, out=proj[0]),
        volume[channels[1]].max(axis=0, out=proj[1]),
        volume[channels[2]].std(axis=0, out=proj[2]),

        # group 1 (zx)
        volume[channels[0]].mean(axis=1, out=proj[3]),
        volume[channels[1]].max(axis=1, out=proj[4]),
        volume[channels[2]].std(axis=1, out=proj[5]),

        # group 2 (zy)
        volume[channels[0]].mean(axis=2, out=proj[6]),
        volume[channels[1]].max(axis=2, out=proj[7]),
        volume[channels[2]].std(axis=2, out=proj[8]),

        if minmax:
            value_clipping = value_clipping or [None] * 3
            for channel in range(proj.shape[0]):
                processor.minmax_scale(proj[channel], value_clipping=value_clipping[channel % 3])

        return proj
