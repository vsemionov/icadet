# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

import sys
import pickle
from io import BytesIO
from pathlib import Path
from collections import defaultdict
from multiprocessing.shared_memory import SharedMemory
from ast import literal_eval
from typing import Optional

import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset

import h5py
import hdf5plugin

from joblib import Parallel, delayed

from tqdm.auto import tqdm

from ..data import DatasetMixin
from ..image import ImageProcessor
from ..dicom import SeriesLoader
from ..transforms import IntensityTransform
from ..utils import DataType, multi_hot_encode, to_torch
from ..specs import CLASS_NAMES, MODALITY_NAMES
from .volume import VolumeProcessor
from .transforms import AffineSampler, TargetTransformer


class VolumeDataset(DatasetMixin, Dataset):
    CACHE_SUBDIR = 'vol'
    SHM_BASE = 'rsna'

    _USE_SHM = False
    _PRELOAD_RAW_FILES = False

    _volume_cache = {}  # class attribute prevents copying to forked workers
    _file_cache = defaultdict(dict)  # stores cache files in memory

    def __init__(
            self,

            name: str,

            data: pd.DataFrame,
            bbox_data: pd.DataFrame,
            localizer_data: pd.DataFrame,
            dataset_path: Path,

            processor: ImageProcessor,
            series_loader: SeriesLoader,
            volume_processor: VolumeProcessor,

            value_clipping: dict,
            value_masking: dict,
            zscore_normalizer: dict,

            affine_sampler: AffineSampler = None,
            intensity_transform: IntensityTransform = None,

            cuda_transforms: bool = False,

            cache_read_path: Path | list[Path] = None,
            cache_write_path: Path = None,
            h5_zstd_clevel: int = None,

            mem_caching: bool = False,
            preload: bool | float = False,
            recache: bool = False,
            num_workers: int = 0,

            debug: bool = False,
            progress: bool = True,
            extra_metadata: bool = False,
    ):
        super().__init__()

        self.name = name

        self.data = data
        self.bbox_data = bbox_data
        self.localizer_data = localizer_data
        self.dataset_path = dataset_path

        self.processor = processor
        self.series_loader = series_loader
        self.volume_processor = volume_processor

        self.value_clipping = value_clipping
        self.value_masking = value_masking
        self.zscore_normalizer = zscore_normalizer

        self.affine_sampler = affine_sampler
        self.intensity_transform = intensity_transform

        self.cuda_transforms = cuda_transforms

        self.cache_read_path = cache_read_path
        self.cache_write_path = cache_write_path
        self.h5_zstd_clevel = h5_zstd_clevel

        self.mem_caching = mem_caching
        self.preload = preload
        self.recache = recache
        self.num_workers = num_workers

        modality_map = dict(zip(MODALITY_NAMES, range(len(MODALITY_NAMES))))
        self.series = data['SeriesInstanceUID'].tolist()  # list of strings
        self.modality = data['Modality'].map(modality_map.__getitem__).tolist()  # list of ints

        bboxes = bbox_data.sort_values('source', key=lambda s: s.map({'targets': 0, 'preds': 1}.__getitem__))
        bboxes = bboxes.groupby('SeriesInstanceUID')['bbox'].agg(lambda s: s.iloc[0])
        bboxes = bboxes.loc[self.series].map(literal_eval)
        bboxes = np.array(bboxes.tolist())  # 3d array
        self.bbox = list(bboxes)  # list of 2d arrays
        assert len(self.bbox) == len(self.series)

        diagnosis_cols = slice(4, -1)
        assert data.columns[diagnosis_cols].tolist() == CLASS_NAMES
        self.positive = (data['Aneurysm Present'] == 1).tolist()  # list of bools
        self.diagnosis = list(data.iloc[:, diagnosis_cols].values.astype(np.int64))  # list of 1d arrays
        assert (np.array(self.diagnosis).any(axis=1) == self.positive).all()

        num_classes = len(CLASS_NAMES)
        class_map = dict(zip(CLASS_NAMES, range(num_classes)))

        positive_series = data['SeriesInstanceUID'][self.positive]
        localizers = localizer_data.set_index('SeriesInstanceUID')
        localizers['cls'] = localizers['location'].map(class_map.__getitem__)
        localizers['coords'] = localizers['coordinates'].map(literal_eval)
        positives = localizers[['SOPInstanceUID', 'coords', 'cls']].groupby('SeriesInstanceUID').agg(list)
        positives = positives.loc[positive_series]
        assert (multi_hot_encode(positives['cls'], num_classes) == np.array(self.diagnosis)[self.positive]).all()
        # structure: {series: [{'SOPInstanceUID': 'id', 'coords': {'x': 10, 'y': 20, ['f': 30]}, 'cls': 5}]}
        self.localizers = {k: list(pd.DataFrame(v).T.to_dict().values()) for k, v in positives.T.to_dict().items()}

        self.target_transformer = TargetTransformer()

        if cache_write_path:
            (self.cache_write_path / self.CACHE_SUBDIR).mkdir(parents=True, exist_ok=True)

        self.debug = debug
        self.progress = progress
        self.extra_metadata = extra_metadata
        self.with_rescale_type = False

        if self.preload:
            self._preload()

    def __len__(self):
        return len(self.series)

    def __getitem__(self, idx):
        series = self.series[idx]
        modality = self.modality[idx]
        bbox = self.bbox[idx]
        positive = self.positive[idx]
        full_diagnosis = self.diagnosis[idx]
        localizers = self.localizers[series] if positive else []

        inputs, targets, full_diagnosis, metadata, pois = self._load(series, bbox, localizers, full_diagnosis)

        x = torch.from_numpy(inputs) if isinstance(inputs, np.ndarray) else inputs
        y = torch.from_numpy(targets)

        x = self._transform_zscore(x, modality, metadata)

        x = x.cpu()

        meta = {'modality': modality, 'full_diagnosis': torch.from_numpy(full_diagnosis)}

        if self.with_rescale_type:
            meta['rescale_type'] = torch.from_numpy(self.encode_rescale_type(metadata['rescale_type']))

        if self.extra_metadata:
            # only intended for visualizations and interactive work
            # doesn't work in training because pytorch is unable to collate the data
            meta.update({  # noqa
                'series': series,
                'bbox': bbox,
                'volume_metadata': metadata,
                'pois': pois,
            })

        return x, y, meta

    def _preload(self):
        def load_file(location):
            cache_dir, filename = location
            if not self._file_cache_has(cache_dir, filename):
                self._file_cache_set(cache_dir, filename)

        def load_volume(idx):
            series = self.series[idx]
            bbox = self.bbox[idx]
            positive = self.positive[idx]
            full_diagnosis = self.diagnosis[idx]
            localizers = self.localizers[series] if positive else []

            self._cached_load(series, bbox, localizers, full_diagnosis)

        def collect(results, tasks):
            loop = tqdm(results, total=len(tasks), desc=f'Preloading {self.name}') if self.progress else results
            for _ in loop:
                pass

        mem_caching = self.mem_caching
        try:
            self.mem_caching = True

            if self._PRELOAD_RAW_FILES:
                cache_dirs = set(np.array([self.cache_read_path]).flatten().tolist() + [self.cache_write_path])
                locations = [(cache_dir, path.name) for cache_dir in cache_dirs if cache_dir
                    for path in (cache_dir / self.CACHE_SUBDIR).glob('*.h5')]
                loader = load_file
                tasks = locations
            else:
                size = int(len(self) * self.preload)
                indices = np.random.RandomState(0).permutation(len(self))[:size]
                loader = load_volume
                tasks = indices

            if self.num_workers:
                parallel = Parallel(n_jobs=self.num_workers, prefer='threads', return_as='generator_unordered')
                results = parallel(delayed(loader)(task) for task in tasks)
            else:
                results = (loader(task) for task in tasks)
            collect(results, tasks)

        finally:
            self.mem_caching = mem_caching

    def _load(
            self,
            series: str,
            bbox: np.ndarray,
            localizers: list[dict],
            full_diagnosis: np.ndarray,
    ):
        crop, metadata, diagnosis = self._cached_load(series, bbox, localizers, full_diagnosis)

        if self.affine_sampler is None:
            transform, xflip = None, False
        else:
            transform, xflip = self.affine_sampler(crop, metadata)

        if self.cuda_transforms and torch.cuda.is_available():
            crop = to_torch(crop).cuda()

        inputs, metadata = self.volume_processor.process(crop, metadata, transform=transform)

        targets, pois = self._recompute_diagnosis(
            series=series,
            localizers=localizers,
            crop=crop,
            inputs=inputs,
            metadata=metadata,
            xflip=xflip,
        )

        full_diagnosis = self.target_transformer(full_diagnosis, xflip)
        diagnosis = self.target_transformer(diagnosis, xflip)

        if (targets != diagnosis).any():
            if self.debug:
                print('Warning: aneurysm(s) cut out, transform too aggressive', file=sys.stderr)

        return inputs, targets, full_diagnosis, metadata, pois

    def _cached_load(self, series: str, bbox: np.ndarray, localizers: list[dict], full_diagnosis: np.ndarray):
        def dequantize(a):
            a = a.astype(np.float32)
            a /= quant_imax
            return a

        quant_dtype = np.uint16
        quant_imax = np.iinfo(quant_dtype).max

        if self.preload or self.mem_caching:
            data = self._vol_cache_get(series)
            if data is not None:
                crop, metadata, diagnosis = data
                crop = dequantize(crop)
                return crop, metadata, diagnosis

        cache_filename = f'{series}.h5'
        cache_order = np.array([self.cache_read_path]).flatten().tolist()
        cache_order.insert(0 if self.recache else len(cache_order), self.cache_write_path)
        for cache_dir in dict.fromkeys(cache_order, None).keys():
            if not cache_dir:
                continue

            try:
                crop, diagnosis, metadata = self._disk_cache_get(cache_dir, cache_filename, bbox)
                if self.recache and self.cache_write_path and cache_dir is not self.cache_write_path:
                    self._disk_cache_set(self.cache_write_path, cache_filename, bbox, crop, diagnosis, metadata)
                break

            except (FileNotFoundError, KeyError):
                continue

        else:
            crop, metadata, diagnosis = self._origin_load(series, bbox, localizers, full_diagnosis)

            # quantize to fit in Kaggle's storage limit
            crop *= quant_imax
            np.rint(crop, out=crop)
            np.clip(crop, 0, quant_imax, out=crop)
            crop = crop.astype(quant_dtype)

            if self.cache_write_path:
                self._disk_cache_set(self.cache_write_path, cache_filename, bbox, crop, diagnosis, metadata)

        if self.mem_caching:
            data = (crop, metadata, diagnosis)
            self._vol_cache_set(series, data)

        crop = dequantize(crop)

        return crop, metadata, diagnosis

    def _origin_load(self, series: str, bbox: np.ndarray, localizers: list[dict], full_diagnosis: np.ndarray):
        series_path = self._series_path(series)
        volume, metadata = self.series_loader.load_volume(series_path)
        rescale_type = metadata['rescale_type']

        crop, metadata = self.volume_processor.crop(volume, metadata, bbox)

        value_clipping = self.value_clipping[rescale_type]
        value_masking = self.value_masking[rescale_type]
        crop = self.processor.split_volume(crop, value_clipping, value_masking)

        diagnosis, _ = self._recompute_diagnosis(
            series=series,
            localizers=localizers,
            crop=crop,
            inputs=None,
            metadata=metadata,
            xflip=False,
        )

        if (diagnosis != full_diagnosis).any():
            print('Warning: aneurysm(s) cropped out, bounding box incorrect', file=sys.stderr)

        return crop, metadata, diagnosis

    def _recompute_diagnosis(
            self,
            series: str,
            localizers: list[dict],
            crop: DataType,
            inputs: Optional[DataType],
            metadata: dict,
            xflip: bool,
    ):
        series_path = self._series_path(series)
        classes = np.arange(len(CLASS_NAMES))
        remap_class = self.target_transformer(classes, xflip)

        pois = [
            {
                'class': (cls := localizer['cls']),
                'effective_class': remap_class[cls].item(),
                'patient_coords': (patient_coords := self.series_loader.patient_position(
                    slice_path=(series_path / f"{localizer['SOPInstanceUID']}.dcm"),
                    frame=(coords := localizer['coords']).get('f'),
                    image_pos=(coords['x'], coords['y']),
                )),
                'visible': self.volume_processor.is_point_visible(
                    patient_coords=patient_coords,
                    crop=crop,
                    inputs=inputs,
                    metadata=metadata,
                ),
            }
            for localizer in localizers
        ]

        classes = [poi['effective_class'] for poi in pois if poi['visible']]
        diagnosis = multi_hot_encode([classes], len(CLASS_NAMES)).reshape(-1)

        return diagnosis, pois

    def _disk_cache_get(self, cache_dir, filename, bbox):
        source = cache_dir / self.CACHE_SUBDIR / filename

        if self._file_cache_has(cache_dir, filename):
            source = self._file_cache_get(cache_dir, filename)

        with h5py.File(source, 'r') as f:
            cached_bbox = f['bbox'][:]
            crop = f['crop'][:]
            diagnosis = f['diagnosis'][:]

            g = f['metadata']
            meta = {key: g[key][:] for key in g.keys()}

        metadata = meta | {'rescale_type': self.decode_rescale_type(meta['rescale_type'])}

        if (cached_bbox != bbox).any():
            print('Warning: bbox mismatch, stale cache', file=sys.stderr)

        return crop, diagnosis, metadata

    def _disk_cache_set(self, cache_dir, filename, bbox, crop, diagnosis, metadata):
        path = cache_dir / self.CACHE_SUBDIR / filename

        compression = hdf5plugin.Zstd(clevel=self.h5_zstd_clevel) if self.h5_zstd_clevel is not None else None
        meta = metadata | {'rescale_type': self.encode_rescale_type(metadata['rescale_type'])}

        with h5py.File(path, mode='w') as f:
            f.create_dataset('bbox', data=bbox)
            f.create_dataset('crop', data=crop, compression=compression)
            f.create_dataset('diagnosis', data=diagnosis)

            g = f.create_group('metadata')
            for key, data in meta.items():
                g.create_dataset(key, data=data)

        if self._file_cache_has(cache_dir, filename):
            self._file_cache_set(cache_dir, filename)

    def _vol_cache_get(self, series):
        data = None
        if self._USE_SHM:
            name = f'{self.SHM_BASE}_{self.CACHE_SUBDIR}_{series}'
            try:
                shm = SharedMemory(name=name, track=False)
                data = pickle.loads(shm.buf)
            except FileNotFoundError:
                pass
        else:
            if series in self._volume_cache:
                data = self._volume_cache[series]
        return data

    def _vol_cache_set(self, series, data):
        if self._USE_SHM:
            name = f'{self.SHM_BASE}_{self.CACHE_SUBDIR}_{series}'
            dump = pickle.dumps(data)
            shm = SharedMemory(name=name, create=True, size=len(dump), track=False)
            shm.buf[:] = dump
        else:
            self._volume_cache[series] = data

    def _file_cache_has(self, cache_dir, filename):
        return filename in self._file_cache[cache_dir]

    def _file_cache_get(self, cache_dir, filename):
        file = self._file_cache[cache_dir][filename]
        file.seek(0)
        return file

    def _file_cache_set(self, cache_dir, filename):
        path = cache_dir / self.CACHE_SUBDIR / filename

        with open(path, 'rb') as orig:
            data = orig.read()

        file = BytesIO(data)
        self._file_cache[cache_dir][filename] = file

    def _series_path(self, series: str):
        return self.dataset_path / 'series' / series
