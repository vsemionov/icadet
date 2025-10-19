# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

from typing import Callable

import numpy as np

import torch

import matplotlib as mpl
import matplotlib.pyplot as plt


def plot_inputs(
        volume: np.ndarray | torch.Tensor,
        meta: dict = None,
        loc: int = None,
        channel: int = 0,
        color: bool = False,
        slice: bool = True,
        flip: bool = True,
        aspect: bool = False,
        normalize: bool = True,
        interpolation: str = None,
        project: Callable = np.mean,
        bar: bool = False,
):
    volume = volume if isinstance(volume, np.ndarray) else volume.numpy()

    if meta is not None:
        metadata = meta['volume_metadata']
        patient_to_input = metadata['crop_to_input'] @ metadata['volume_to_crop'] @ \
            metadata['dicom_to_volume'] @ np.linalg.inv(metadata['dicom_to_patient'])
        points = [
            (patient_to_input @ np.r_[poi['patient_coords'], [1]])[:3]
            for poi in meta['pois'] if poi['visible']
        ]

        input_to_patient = np.linalg.inv(patient_to_input)
        volume_size = np.array(volume.shape[1:][::-1])
        origin = input_to_patient @ [0, 0, 0, 1]
        voxel_sizes = [
            np.linalg.norm((input_to_patient @ coords - origin)[:3]) / (size - 1)
            for coords, size in zip(np.c_[np.diag(volume_size - 1), [1, 1, 1]], volume_size)
        ]

    else:
        points = []
        voxel_sizes = np.ones(3)

    if color:
        volume = volume.transpose(1, 2, 3, 0)
    else:
        volume = volume[channel]

    flip_axes = np.array([0, 2])

    fig, axs = plt.subplots(1, 3, figsize=(18, 6))
    for axis in range(3):
        ax = axs[axis]
        axes = [a for a in range(3) if a != 2 - axis]

        if slice:
            if loc is None or not points:
                slices = np.split(volume, 1, axis=axis)
                image = slices[len(slices) // 2][0]
            else:
                vol_axes = [axis] + [a for a in range(3) if a != axis]
                image = volume.transpose(vol_axes)[round(points[loc][2 - axis])]
        else:
            image = project(volume, axis=axis)

        flip_mask = [a in flip_axes for a in range(3) if a != axis]
        proj_flips = np.arange(2)[flip_mask]
        if flip:
            image = np.flip(image, axis=tuple(proj_flips))

        if aspect:
            ratio = voxel_sizes[axes[1]] / voxel_sizes[axes[0]]
            mh = 10 / voxel_sizes[axes[1]]
            mw = mh * ratio
        else:
            ratio = None
            mw = mh = max(image.shape[:2]) / 10

        kwargs = {} if normalize else {'vmin': 0, 'vmax': 1}
        ai = ax.imshow(image, cmap='gray', aspect=ratio, interpolation=interpolation, **kwargs)

        for pi, point in enumerate(points):
            center = point[axes]
            if flip:
                center[1 - proj_flips] = (np.array(image.shape[::-1]) - center -1)[1 - proj_flips]
            alpha = 1 if pi == loc else 0.5
            ax.add_patch(mpl.patches.Ellipse(center, mw, mh, linewidth=4, fill=False, color='k', alpha=alpha))
            ax.add_patch(mpl.patches.Ellipse(center, mw, mh, linewidth=2, fill=False, color='w', alpha=alpha))

        if bar:
            fig.colorbar(ai)

        ax.axis('off')

    plt.show()
