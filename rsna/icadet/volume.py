# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

from typing import Optional

import numpy as np

import torch
import torch.nn.functional as F

from ..image import ImageProcessor
from ..utils import DataType, scale_matrix, to_torch
from .. import boxes


class VolumeProcessor:
    def __init__(
            self,
            processor: ImageProcessor,
            crop_expansion: float = 0,
            volume_padding: str = 'zeros',
    ):
        self.processor = processor
        self.crop_expansion = crop_expansion
        self.volume_padding = volume_padding

    def crop(self, volume: np.ndarray, metadata: dict, bbox: np.ndarray):
        xmin, xmax, ymin, ymax, zmin, zmax = self._get_crop_extents(volume, bbox)
        crop = volume[:, zmin:zmax, ymin:ymax, xmin:xmax]

        transform = np.eye(4)
        transform[:3, 3] = -xmin, -ymin, -zmin

        metadata['crop_shape'] = crop.shape
        metadata['volume_shape'] = volume.shape
        metadata['volume_to_crop'] = transform

        return crop, metadata

    def process(self, crop: DataType, metadata: dict, transform: np.ndarray = None):
        processor = self.processor
        model_shape = crop.shape[0], processor.num_slices, processor.image_size, processor.image_size
        crop_sizes = np.array(crop.shape[1:][::-1])
        model_sizes = np.array(model_shape[1:][::-1])

        normalize = np.eye(4)
        normalize[:3, :3] = np.diag(2 / crop_sizes)
        normalize[:3, 3] = 1 / crop_sizes - 1

        unnormalize = np.eye(4)
        unnormalize[:3, :3] = np.diag(crop_sizes / 2)
        unnormalize[:3, 3] = (crop_sizes - 1) / 2

        interpolate = scale_matrix(crop_sizes, model_sizes)

        if transform is None:
            inputs = processor.resize_volume(crop)
            crop_to_input = interpolate

        else:
            crop_to_input = interpolate @ transform

            is_numpy = isinstance(crop, np.ndarray)
            crop = to_torch(crop) if is_numpy else crop

            theta = normalize @ np.linalg.inv(transform) @ unnormalize
            theta = torch.from_numpy(theta)[:3].unsqueeze(0).to(device=crop.device, dtype=torch.float32)
            size = [1, *model_shape]
            grid = F.affine_grid(theta, size, align_corners=False)

            crop = crop.view((1,) + crop.shape)
            mode = 'nearest' if 'nearest' in self.processor.volume_interpolation else 'bilinear'  # cubic not supported
            inputs = F.grid_sample(crop, grid, mode=mode, padding_mode=self.volume_padding, align_corners=False)
            inputs = inputs.view(inputs.shape[1:])
            inputs = inputs.numpy() if is_numpy else inputs

        metadata['crop_to_input'] = crop_to_input

        return inputs, metadata

    def volume_coords(self, patient_coords: np.ndarray, metadata: dict):
        patient_to_dicom = np.linalg.inv(metadata['dicom_to_patient'])
        dicom_to_volume = metadata['dicom_to_volume']
        volume_coords = dicom_to_volume @ patient_to_dicom @ np.r_[patient_coords, [1]]
        return volume_coords[:3]

    def crop_coords(self, volume_coords: np.ndarray, metadata: dict):
        volume_to_crop = metadata['volume_to_crop']
        crop_coords = volume_to_crop @ np.r_[volume_coords, [1]]
        return crop_coords[:3]

    def input_coords(self, crop_coords: np.ndarray, metadata: dict):
        crop_to_input = metadata['crop_to_input']
        input_coords = crop_to_input @ np.r_[crop_coords, [1]]
        return input_coords[:3]

    def is_point_visible(self, patient_coords: np.ndarray, crop: DataType, inputs: Optional[DataType], metadata: dict):
        in_bounds = lambda coords, shape: ((coords >= -0.5) & (coords < np.array(shape[1:][::-1]) - 0.5)).all()

        volume_coords = self.volume_coords(patient_coords, metadata)
        if not in_bounds(volume_coords, metadata['volume_shape']):
            # can happen if dicom was upsampled with align_corners=False
            return False

        crop_coords = self.crop_coords(volume_coords, metadata)
        if not in_bounds(crop_coords, crop.shape):
            return False

        if inputs is not None:
            input_coords = self.input_coords(crop_coords, metadata)
            if not in_bounds(input_coords, inputs.shape):
                return False

        return True

    def _get_crop_extents(self, volume: np.ndarray, bbox: np.ndarray):
        sizes = np.array(volume.shape[1:][::-1]).reshape(-1, 1)

        extents = bbox.copy()
        extents[:, 1] *= self.crop_expansion + 1
        extents = boxes.xw2xx(boxes.cw2xw(extents)) * sizes
        extents[:, 0] = np.floor(extents[:, 0])
        extents[:, 1] = np.ceil(extents[:, 1])
        extents = extents.clip(0, sizes).astype(np.int64)
        xmin, xmax, ymin, ymax, zmin, zmax = extents.flatten().tolist()

        return xmin, xmax, ymin, ymax, zmin, zmax
