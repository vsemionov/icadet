# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

from typing import Union

import numpy as np

import torch

import matplotlib as mpl
import matplotlib.pyplot as plt

from .. import boxes


def plot_projection(
    proj: Union[np.ndarray, torch.Tensor],
    bboxes: Union[np.ndarray, list[np.ndarray]] = None,
    color: bool = False,
    channel: int = 0,
    figsize=(18, 6),
    flip: bool = True,
    normalize: bool = True,
    interpolation: str = None,
    cmap: str = 'gray',
):
    proj = proj if isinstance(proj, np.ndarray) else proj.cpu().numpy()
    flip_axes = np.array([0, 2])
    group_size = proj.shape[0] // 3
    if color:
        images = [proj[i * group_size : (i + 1) * group_size].transpose(1, 2, 0) for i in range(3)]
    else:
        images = [proj[i * group_size + channel] for i in range(3)]

    if bboxes is None:
        bboxes = []
    elif isinstance(bboxes, (np.ndarray, torch.Tensor)):
        bboxes = [bboxes]

    fig, axs = plt.subplots(nrows=1, ncols=3, figsize=figsize)
    for axis, ax in enumerate(axs):
        image = images[axis]
        flip_mask = [a in flip_axes for a in range(3) if a != axis]
        proj_flips = np.arange(2)[flip_mask]
        if flip:
            image = np.flip(image, axis=tuple(proj_flips))
        kwargs = {} if normalize else {'vmin': 0, 'vmax': 1}
        ax.imshow(image, cmap=cmap, interpolation=interpolation, **kwargs)
        axes = [a for a in range(3) if a != 2 - axis]

        for bbox, color in zip(bboxes, ['w', 'r']):
            bbox = bbox if isinstance(bbox, np.ndarray) else bbox.cpu().numpy()
            bbox = bbox.copy()
            if flip:
                bbox[2 - flip_axes, 0] = 1 - bbox[2 - flip_axes, 0]
            bbox = boxes.cw2xw(bbox)
            bbox = bbox[axes]
            bbox[0] *= image.shape[1]
            bbox[1] *= image.shape[0]
            rect1 = mpl.patches.Rectangle(bbox[:, 0], *bbox[:, 1], color='k', lw=4, fill=False)
            rect2 = mpl.patches.Rectangle(bbox[:, 0], *bbox[:, 1], color=color, lw=2, fill=False)
            ax.add_patch(rect1)
            ax.add_patch(rect2)

        ax.axis('off')

    plt.tight_layout()
    plt.show()
