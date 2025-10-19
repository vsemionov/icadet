# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

from collections import defaultdict

import numpy as np

import torch
from torch.utils.data import DataLoader

from tqdm.auto import tqdm

from .image import ImageProcessor
from .transforms import IntensityTransform


class DatasetMixin:
    _RESCALE_TYPES = dict(enumerate([
        None,
        'HU',
    ]))
    _RESCALE_CODES = {v: k for k, v in _RESCALE_TYPES.items()}


    zscore_normalizer: dict
    processor: ImageProcessor
    intensity_transform: IntensityTransform


    def _transform_zscore(self, x: torch.Tensor, modality: int, metadata: dict):
        has_transform = self.intensity_transform is not None
        intensity_transform = self.intensity_transform if has_transform else lambda x, *args, **kwargs: x

        config = self.zscore_normalizer[metadata['rescale_type']]
        normalizer, stats = config or (None, None)

        if normalizer is None:
            x = intensity_transform(x, modality, metadata)

        elif normalizer == 'dataset':
            x = intensity_transform(x, modality, metadata)
            stats = tuple(torch.tensor(s, device=x.device) for s in stats)
            self.processor.zscore_scale(x, stats=stats)

        elif normalizer == 'instance':
            assert stats is None
            # normalize with prior volume stats to prevent canceling out the transform
            stats = torch.std_mean(x.view(x.shape[0], -1), dim=1, correction=1)[::-1] if has_transform else None
            x = intensity_transform(x, modality, metadata)
            self.processor.zscore_scale(x, stats=stats)

        else:
            assert False

        return x

    @classmethod
    def encode_rescale_type(cls, rescale_type: str):
        return np.array([cls._RESCALE_CODES[rescale_type]])

    @classmethod
    def decode_rescale_type(cls, rescale_type: np.ndarray):
        return cls._RESCALE_TYPES[rescale_type[0].item()]


def compute_stats(dataloader: DataLoader, dump: bool = False):
    stats = {}
    for inputs, _, metadata in tqdm(dataloader, desc='Computing statistics'):
        for x, rescale_type in zip(inputs, metadata['rescale_type']):
            rescale_type = DatasetMixin.decode_rescale_type(rescale_type.cpu().numpy())
            x = x.numpy().reshape(x.shape[0], -1).astype(np.float64)
            data = stats.setdefault(rescale_type, defaultdict(lambda: np.zeros(x.shape[0], dtype=np.float64)))

            data['total'] += x.sum(axis=1)
            data['sumsq'] += (x ** 2).sum(axis=1)
            data['count'] = (data['count'] if 'count' in data else 0) + x.shape[1]

    for rt in stats:
        s = stats[rt]
        s['mean'] = s['total'] / s['count']
        s['var'] = s['sumsq'] / s['count'] - s['mean'] ** 2
        s['std'] = np.sqrt(s['var'])

    if dump:
        for rt, data in stats.items():
            if rt:
                print(f'{rt}:')
                for key in ['mean', 'std']:
                    print(f' * {key}: [{", ".join(f"{x:.3f}" for x in data[key])}]')

    return stats
