# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

from pathlib import Path

import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset

import h5py

from ..data import DatasetMixin
from ..image import ImageProcessor
from ..dicom import SeriesLoader
from ..transforms import IntensityTransform
from ..utils import scale_matrix
from .. import boxes
from ..specs import MODALITY_NAMES
from .mask import MaskLoader
from .proj import VolumeProjector
from .transforms import RandomAffine


class ProjectionDataset(DatasetMixin, Dataset):
    CACHE_SUBDIR = 'proj'

    _memory_cache = {}  # class attribute prevents copying to forked workers

    def __init__(
            self,

            data: pd.DataFrame,
            dataset_path: Path,

            processor: ImageProcessor,
            series_loader: SeriesLoader,
            mask_loader: MaskLoader,
            projector: VolumeProjector,

            value_clipping_vol: dict,
            value_clipping_proj: dict,
            value_masking: dict,
            proj_channels: dict,
            zscore_normalizer: dict,

            random_affine: RandomAffine = None,
            intensity_transform: IntensityTransform = None,

            has_targets: bool = True,

            cache_read_path: Path | list[Path] = None,
            cache_write_path: Path = None,
            mem_caching: bool = False,
    ):
        super().__init__()

        self.data = data
        self.dataset_path = dataset_path

        self.processor = processor
        self.series_loader = series_loader
        self.mask_loader = mask_loader
        self.projector = projector

        self.value_clipping_vol = value_clipping_vol
        self.value_clipping_proj = value_clipping_proj
        self.value_masking = value_masking
        self.proj_channels = proj_channels
        self.zscore_normalizer = zscore_normalizer

        self.random_affine = random_affine
        self.intensity_transform = intensity_transform

        self.has_targets = has_targets

        self.cache_read_path = cache_read_path
        self.cache_write_path = cache_write_path
        self.mem_caching = mem_caching

        modality_map = dict(zip(MODALITY_NAMES, range(len(MODALITY_NAMES))))
        self.series = data['SeriesInstanceUID'].tolist()
        self.modality = data['Modality'].map(modality_map.__getitem__).tolist()

        if cache_write_path:
            (self.cache_write_path / self.CACHE_SUBDIR).mkdir(parents=True, exist_ok=True)

        self.with_rescale_type = False

    def __len__(self):
        return len(self.series)

    def __getitem__(self, idx):
        series = self.series[idx]
        modality = self.modality[idx]

        proj, bbox, metadata = self._load(series)

        if self.random_affine is not None:
            bbox = self.random_affine(proj, bbox)

        x = torch.from_numpy(proj)
        y = torch.from_numpy(bbox).float() if self.has_targets else None

        x = self._transform_zscore(x, modality, metadata)

        meta = {'modality': modality}

        if self.with_rescale_type:
            meta['rescale_type'] = torch.from_numpy(self.encode_rescale_type(metadata['rescale_type']))

        return (x, y, meta) if self.has_targets else (x, meta)

    def _load(self, series: str):
        if series in self._memory_cache:
            return self._memory_cache[series]

        cache_subdir = self.CACHE_SUBDIR
        cache_filename = f'{series}.h5'

        cache_read_path = np.array([self.cache_read_path]).flatten().tolist()
        for cache_dir in dict.fromkeys([*cache_read_path, self.cache_write_path], None).keys():
            if not cache_dir:
                continue

            try:
                cache_path = cache_dir / cache_subdir / cache_filename
                with h5py.File(cache_path, 'r') as f:
                    proj = f['proj'][:]
                    bbox = f['bbox'][:] if self.has_targets else None
                    g = f['metadata']
                    meta = {key: g[key][:] for key in g.keys()}
                metadata = meta | {'rescale_type': self.decode_rescale_type(meta['rescale_type'])}
                break

            except (FileNotFoundError, KeyError):
                continue

        else:
            proj, bbox, metadata = self._origin_load(series)

            if self.cache_write_path:
                cache_path = self.cache_write_path / cache_subdir / cache_filename
                meta = metadata | {'rescale_type': self.encode_rescale_type(metadata['rescale_type'])}
                with h5py.File(cache_path, mode='w') as f:
                    f.create_dataset('proj', data=proj)
                    if self.has_targets:
                        f.create_dataset('bbox', data=bbox)
                    g = f.create_group('metadata')
                    for key, data in meta.items():
                        g.create_dataset(key, data=data)

        if self.mem_caching:
            self._memory_cache[series] = proj, bbox, metadata

        return proj, bbox, metadata

    def _origin_load(self, series: str):
        series_path = self.dataset_path / 'series' / series
        volume, metadata = self.series_loader.load_volume(series_path)
        rescale_type = metadata['rescale_type']
        volume_shape = volume.shape

        volume = self.processor.resize_volume(volume)
        metadata['volume_to_proc'] = scale_matrix(np.array(volume_shape[1:][::-1]), np.array(volume.shape[1:][::-1]))

        vol_clipping = self.value_clipping_vol[rescale_type]
        vol_masking = self.value_masking[rescale_type]
        volume = self.processor.split_volume(volume, vol_clipping, vol_masking, scale=None)

        proj_channels = self.proj_channels[rescale_type]
        proj_clipping = self.value_clipping_proj[rescale_type]
        proj = self.projector.project(volume, proj_channels, value_clipping=proj_clipping)

        if self.has_targets:
            mask = self.mask_loader.load_mask(series, volume_shape=volume_shape)
            bbox = boxes.compute_bbox(mask)
        else:
            bbox = None

        return proj, bbox, metadata
