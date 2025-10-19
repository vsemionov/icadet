# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

import sys
from pathlib import Path

import numpy as np

from sklearn.cluster import DBSCAN

import nibabel as nib

from ..image import ImageProcessor


class MaskLoader:
    def __init__(
            self,
            dataset_path: Path,
            dataset_version: int,
            processor: ImageProcessor,
            seg_major_eps: float,
            seg_major_n: int,
            transposed_masks: set[str] = None,
            debug: bool = False,
    ):
        self.dataset_path = dataset_path
        self.dataset_version = dataset_version
        self.processor = processor
        self.seg_major_eps = seg_major_eps
        self.seg_major_n = seg_major_n
        self.transposed_masks = transposed_masks
        self.debug = debug

    def load_mask(self, series: str, volume_shape: tuple = None):
        subdir = series if self.dataset_version == 1 else '.'
        path = self.dataset_path / 'segmentations' / subdir / f'{series}_cowseg.nii'
        mask = nib.load(path).get_fdata(dtype=np.float32)
        mask = mask.transpose(2, 1, 0)
        processor = self.processor

        if volume_shape is not None and mask.shape != volume_shape[1:]:
            print(f'Warning: mask shape {mask.shape} differs from volume {volume_shape[1:]}', file=sys.stderr)

        mask = np.expand_dims(mask, 0)
        mask = processor.resize_volume(mask, interpolation='nearest-exact', align_corners=None)
        mask = mask.squeeze(0)

        flips = [1]  # all mask are Y-flipped

        if series in self.transposed_masks:
            mask = mask.transpose(1, 0, 2)
            if self.debug:
                print(f'Transposed mask Y-Z axes', file=sys.stderr)

        # check if other flipping is necessary (some masks have other flipped axes)
        rights = (mask == 9).any(axis=(0, 1))  # Right Middle Cerebral Artery
        lefts = (mask == 10).any(axis=(0, 1))  # Left Middle Cerebral Artery
        downs = (mask == 1).any(axis=(1, 2))  # Other Posterior Circulation
        ups = ((mask >= 11) & (mask <= 13)).any(axis=(1, 2))  # L/R Ant. Cer., Ant. Comm.

        rights, lefts = np.argwhere(rights), np.argwhere(lefts)
        downs, ups = np.argwhere(downs), np.argwhere(ups)

        if rights.size and lefts.size:
            if lefts.mean() < rights.mean():
                flips.append(2)
                if self.debug:
                    print(f'Flipped mask X axis', file=sys.stderr)
        else:
            print('Warning: unable to determine X flip - missing class(es)', file=sys.stderr)

        if downs.size and ups.size:
            if ups.mean() < downs.mean():
                flips.append(0)
                if self.debug:
                    print(f'Flipped mask Z axis', file=sys.stderr)
        else:
            print('Warning: unable to determine Z flip - missing class(es)', file=sys.stderr)

        mask = np.flip(mask, axis=flips)

        # remove distant blobs
        mask *= self._filter_largest_cluster(mask, self.seg_major_eps, self.seg_major_n)

        return mask


    def _filter_largest_cluster(self, mask, radius, min_neighbors):
        result = np.zeros_like(mask, dtype=bool)

        coords = np.argwhere(mask)
        if coords.size == 0:
            return result

        clustering = DBSCAN(
            eps=radius,
            min_samples=(min_neighbors + 1),
            metric='euclidean',
        ).fit(coords)

        labels = clustering.labels_
        valid_mask = labels != -1
        if not np.any(valid_mask):
            return result

        unique_labels, counts = np.unique(labels[valid_mask], return_counts=True)
        largest_label = unique_labels[np.argmax(counts)]

        largest_coords = coords[labels == largest_label]
        result[tuple(largest_coords.T)] = True

        return result
