# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

import numpy as np

from ..utils import DataType
from ..specs import CLASS_NAMES


class AffineSampler:
    def __init__(
            self,

            xflip_prob: float = 0.5,
            yflip_prob: float = 0,
            zflip_prob: float = 0,

            xscale_range: tuple[float, float] = (0.9, 1.1),
            yscale_range: tuple[float, float] = (0.9, 1.1),
            zscale_range: tuple[float, float] = (0.9, 1.1),

            xrotate_range: tuple[float, float] = (-10, 10),
            yrotate_range: tuple[float, float] = (-10, 10),
            zrotate_range: tuple[float, float] = (-10, 10),

            xtranslate_range: tuple[float, float] = (-0.1, 0.1),
            ytranslate_range: tuple[float, float] = (-0.1, 0.1),
            ztranslate_range: tuple[float, float] = (-0.1, 0.1),

            random_seed: int = None,
    ):
        self.flip_prob = np.array([xflip_prob, yflip_prob, zflip_prob])
        self.scale_range = np.array([xscale_range, yscale_range, zscale_range])
        self.rotate_range = np.array([xrotate_range, yrotate_range, zrotate_range])
        self.translate_range = np.array([xtranslate_range, ytranslate_range, ztranslate_range])

        self._generator = np.random.RandomState(random_seed) if random_seed is not None else None

    def __call__(self, volume: np.ndarray, metadata: dict):
        volume_size = np.array(volume.shape[1:][::-1])

        dicom_to_volume = metadata['dicom_to_volume']
        dicom_to_patient = metadata['dicom_to_patient']
        volume_to_patient = dicom_to_patient @ np.linalg.inv(dicom_to_volume)
        origin = volume_to_patient @ [0, 0, 0, 1]
        voxel_size = np.array([
            np.linalg.norm((volume_to_patient @ coords - origin)[:3]) / (size - 1)
            for coords, size in zip(np.c_[np.diag(volume_size - 1), [1, 1, 1]], volume_size)
        ])

        transform = np.eye(4)
        center = (volume_size - 1) / 2
        transform[:3, 3] -= center

        flip = self.generator.rand(3) < self.flip_prob
        transform[:3] *= flip.reshape(-1, 1) * -2 + 1
        xflip = flip[0].item()

        scale = self.generator.rand(3) * np.diff(self.scale_range, axis=-1).flatten() + self.scale_range[:, 0]
        transform[:3] *= scale.reshape(-1, 1)

        rot_order = np.random.permutation(3)
        rot_angle = self.generator.rand(3) * np.diff(self.rotate_range, axis=-1).flatten() + self.rotate_range[:, 0]
        rot_angle *= np.pi / 180

        ax, ay, az = rot_angle
        sin, cos = np.sin, np.cos
        rot_x, rot_y, rot_z = np.eye(4), np.eye(4), np.eye(4)
        rot_x[:3, :3] = np.array([[1, 0, 0], [0, cos(ax), -sin(ax)], [0, sin(ax), cos(ax)]])
        rot_y[:3, :3] = np.array([[cos(ay), 0, sin(ay)], [0, 1, 0], [-sin(ay), 0, cos(ay)]])
        rot_z[:3, :3] = np.array([[cos(az), -sin(az), 0], [sin(az), cos(az), 0], [0, 0, 1]])

        transform[:3] *= voxel_size.reshape(-1, 1)  # work in world coordinates to preserve shear
        rot1, rot2, rot3 = np.array([rot_x, rot_y, rot_z])[rot_order]
        transform = rot3 @ rot2 @ rot1 @ transform
        transform[:3] /= voxel_size.reshape(-1, 1)

        offset = self.generator.rand(3) * np.diff(self.translate_range, axis=-1).flatten() + self.translate_range[:, 0]
        transform[:3, 3] += offset * volume_size

        transform[:3, 3] += center
        return transform, xflip

    @property
    def generator(self):
        return self._generator if self._generator is not None else np.random


class TargetTransformer:
    def __init__(self):
        self.left_classes = [i for i, name in enumerate(CLASS_NAMES) if 'left' in name.lower()]
        self.right_classes = [i for i, name in enumerate(CLASS_NAMES) if 'right' in name.lower()]
        assert (np.array(self.right_classes) == np.array(self.left_classes) + 1).all()

    def __call__(self, cls_or_idx: DataType, xflip: bool):
        targets = cls_or_idx.copy() if isinstance(cls_or_idx, np.ndarray) else cls_or_idx.clone()

        if xflip:
            lc, rc = self.left_classes, self.right_classes
            targets[..., lc + rc] = targets[..., rc + lc]

        return targets
