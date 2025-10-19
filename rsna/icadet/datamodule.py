# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, train_test_split

import torch
from torch.utils.data import DataLoader

import pytorch_lightning as pl
from pytorch_lightning.utilities import rank_zero_only, rank_zero_warn

from ..image import ImageProcessor
from ..dicom import SeriesLoader
from ..transforms import IntensityTransform
from ..utils import multi_hot_encode
from ..specs import CLASS_NAMES
from .volume import VolumeProcessor
from .transforms import AffineSampler
from .dataset import VolumeDataset
from . import conf


class ICADetectorDataModule(pl.LightningDataModule):
    def __init__(
            self,

            dataset_path: Path,
            input_path: Path,
            dataset_version: int = conf.DATASET_VERSION,

            cache_read_path: Path | list[Path] = None,
            cache_write_path: Path = None,
            h5_zstd_clevel: int = conf.H5_ZSTD_CLEVEL,

            mem_caching: bool = False,
            preload: bool | float = False,
            recache: bool = False,

            data_frac: float = conf.DATA_FRAC,
            val_size: float = conf.VAL_SIZE,
            data_fold: int = conf.DATA_FOLD,
            dataset_seed: int = conf.DATASET_SEED,
            dataloader_seed: int = conf.DATALOADER_SEED,

            image_size: int = conf.IMAGE_SIZE,
            num_slices: int = conf.NUM_SLICES,

            crop_expansion: float = conf.CROP_EXPANSION,

            image_interpolation: int = conf.IMAGE_INTERPOLATION,
            volume_interpolation: str = conf.VOLUME_INTERPOLATION,
            volume_padding: str = conf.VOLUME_PADDING,

            orientation_eps_deg: float = conf.ORIENTATION_EPS_DEG,
            max_misoriented: int = conf.MAX_MISORIENTED,

            rescale_values: bool = conf.RESCALE_VALUES,
            value_clipping: dict = conf.VALUE_CLIPPING,
            value_masking: dict = conf.VALUE_MASKING,
            zscore_normalizer: dict = conf.ZSCORE_NORMALIZER,

            xflip_prob: float = conf.XFLIP_PROB,
            yflip_prob: float = conf.YFLIP_PROB,
            zflip_prob: float = conf.ZFLIP_PROB,
            xscale_range: tuple[float, float] = conf.XSCALE_RANGE,
            yscale_range: tuple[float, float] = conf.YSCALE_RANGE,
            zscale_range: tuple[float, float] = conf.ZSCALE_RANGE,
            xrotate_range: tuple[float, float] = conf.XROTATE_RANGE,
            yrotate_range: tuple[float, float] = conf.YROTATE_RANGE,
            zrotate_range: tuple[float, float] = conf.ZROTATE_RANGE,
            xtranslate_range: tuple[float, float] = conf.XTRANSLATE_RANGE,
            ytranslate_range: tuple[float, float] = conf.YTRANSLATE_RANGE,
            ztranslate_range: tuple[float, float] = conf.ZTRANSLATE_RANGE,
            brightness_range: tuple[float, float] = conf.BRIGHTNESS_RANGE,
            contrast_range: tuple[float, float] = conf.CONTRAST_RANGE,
            log_gamma_range: tuple[float, float] = conf.LOG_GAMMA_RANGE,
            bias_field_first: bool = conf.BIAS_FIELD_FIRST,
            bias_field_order: int = conf.BIAS_FIELD_ORDER,
            bias_field_range: tuple[float, float] | dict = conf.BIAS_FIELD_RANGE,
            noise_sigma: float = conf.NOISE_SIGMA,
            slicewise_transform: bool = conf.SLICEWISE_TRANSFORM,

            cuda_transforms: bool = conf.CUDA_TRANSFORMS,

            batch_size: int = conf.BATCH_SIZE,
            num_workers: int = conf.NUM_WORKERS,

            debug: bool = conf.DEBUG,
            extra_metadata: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.dataset_path = dataset_path
        self.input_path = input_path
        self.dataset_version = dataset_version

        self.cache_read_path = cache_read_path
        self.cache_write_path = cache_write_path
        self.h5_zstd_clevel = h5_zstd_clevel

        self.mem_caching = mem_caching
        self.preload = preload
        self.recache = recache

        self.data_frac = data_frac
        self.val_size = val_size
        self.data_fold = data_fold
        self.dataset_seed = dataset_seed
        self.dataloader_seed = dataloader_seed

        self.image_size = image_size
        self.num_slices = num_slices

        self.crop_expansion = crop_expansion

        self.image_interpolation = image_interpolation
        self.volume_interpolation = volume_interpolation
        self.volume_padding = volume_padding
        self.value_clipping = value_clipping

        self.orientation_eps_deg = orientation_eps_deg
        self.max_misoriented = max_misoriented

        self.rescale_values = rescale_values
        self.value_clipping = value_clipping
        self.value_masking = value_masking
        self.zscore_normalizer = zscore_normalizer

        self.xflip_prob = xflip_prob
        self.yflip_prob = yflip_prob
        self.zflip_prob = zflip_prob
        self.xscale_range = xscale_range
        self.yscale_range = yscale_range
        self.zscale_range = zscale_range
        self.xrotate_range = xrotate_range
        self.yrotate_range = yrotate_range
        self.zrotate_range = zrotate_range
        self.xtranslate_range = xtranslate_range
        self.ytranslate_range = ytranslate_range
        self.ztranslate_range = ztranslate_range
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.log_gamma_range = log_gamma_range
        self.bias_field_first = bias_field_first
        self.bias_field_order = bias_field_order
        self.bias_field_range = bias_field_range
        self.noise_sigma = noise_sigma
        self.slicewise_transform = slicewise_transform

        self.cuda_transforms = cuda_transforms

        self.batch_size = batch_size
        self.num_workers = num_workers

        self.debug = debug
        self.extra_metadata = extra_metadata

        self._prepare_metadata()

    def _prepare_metadata(self):
        self.all_data = pd.read_csv(self.dataset_path / 'train.csv')
        self.all_localizer_data = pd.read_csv(self.dataset_path / 'train_localizers.csv')
        self.bbox_data = pd.read_csv(self.input_path / 'cowlocs.csv')

        data = self.all_data.set_index('SeriesInstanceUID')
        localizer_data = self.all_localizer_data.set_index('SeriesInstanceUID')

        avail_series = set(f.name for f in (self.dataset_path / 'series').glob('*') if f.is_dir())
        avail_data = data[data.index.isin(avail_series)]
        expected_size = 4405 if self.dataset_version == 1 else 4348
        num_missing = expected_size - len(avail_data)
        if num_missing:
            rank_zero_warn(f'{num_missing} series missing')

        is_avail = localizer_data.apply(
            lambda row: Path(self.dataset_path / 'series' / row.name / f"{row['SOPInstanceUID']}.dcm").exists(),
            axis=1,
        )
        avail_localizers = localizer_data[is_avail]
        num_missing = len(localizer_data) - len(avail_localizers)
        if num_missing:
            num_series = localizer_data.index[~is_avail].nunique()
            rank_zero_warn(f'{num_missing} localizer slices missing for {num_series} series')

        is_stale = ~avail_localizers.index.isin(avail_data.index)
        num_stale = is_stale.sum()
        if num_stale:
            num_stale_series = avail_localizers.index[is_stale].nunique()
            rank_zero_warn(f'{num_stale} stale localizers for {num_stale_series} series')

        diagnosis_cols = slice(3, -1)
        assert avail_data.columns[diagnosis_cols].tolist() == CLASS_NAMES
        avail_data = avail_data.copy()
        avail_data['diagnosis'] = avail_data.iloc[:, diagnosis_cols].values.tolist()
        class_map = dict(zip(CLASS_NAMES, range(len(CLASS_NAMES))))
        avail_localizers = avail_localizers.copy()
        avail_localizers['cls'] = avail_localizers['location'].map(class_map.__getitem__)
        multihot = lambda classes: multi_hot_encode([classes], num_classes=len(CLASS_NAMES))[0].tolist()
        localized = avail_localizers['cls'].groupby('SeriesInstanceUID').agg(multihot)
        avail_data['localized'] = localized
        avail_data['localized'] = avail_data['localized'].map(
            lambda v: v if isinstance(v, list) else [0] * len(CLASS_NAMES))

        localized_data = avail_data[avail_data['diagnosis'] == avail_data['localized']]
        num_mislocalized = len(avail_data) - len(localized_data)
        if num_mislocalized:
            rank_zero_warn(f'{num_mislocalized} mislocalized diagnoses')

        all_raw_data = self.all_data[self.all_data['SeriesInstanceUID'].isin(localized_data.index)]
        self.localizer_data = self.all_localizer_data[
            self.all_localizer_data['SeriesInstanceUID'].isin(localized_data.index)]

        stratify_cols = ['Modality', 'Aneurysm Present']
        random_state = np.random.RandomState(self.dataset_seed)
        self.raw_data, _ = train_test_split(
            all_raw_data,
            train_size=self.data_frac,
            stratify=all_raw_data[stratify_cols],
            shuffle=True,
            random_state=random_state,
        ) if self.data_frac != 1 else (all_raw_data, None)
        if self.data_fold is None:
            raw_train_data, raw_val_data = train_test_split(
                self.raw_data,
                test_size=self.val_size,
                stratify=self.raw_data[stratify_cols],
                shuffle=True,
                random_state=random_state,
            )
        else:
            n_splits = round(1 / self.val_size)
            assert n_splits == 1 / self.val_size
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            stratify = self.raw_data.groupby(stratify_cols).ngroup()  # convert to single label for SKF
            folds = skf.split(self.raw_data, stratify)
            train_idxs, val_idxs = list(folds)[self.data_fold]
            raw_train_data, raw_val_data = self.raw_data.iloc[train_idxs], self.raw_data.iloc[val_idxs]

        self.train_data = raw_train_data[~raw_train_data['SeriesInstanceUID'].isin(conf.CORRUPTED_SERIES)]
        self.val_data = raw_val_data[~raw_val_data['SeriesInstanceUID'].isin(conf.CORRUPTED_SERIES)]

        train_series = set(self.train_data['SeriesInstanceUID'])
        val_series = set(self.val_data['SeriesInstanceUID'])
        raw_series = set(self.raw_data['SeriesInstanceUID'])

        self.train_bbox_data = self.bbox_data[self.bbox_data['SeriesInstanceUID'].isin(train_series)]
        self.val_bbox_data = self.bbox_data[self.bbox_data['SeriesInstanceUID'].isin(val_series)]
        self.raw_bbox_data = self.bbox_data[self.bbox_data['SeriesInstanceUID'].isin(raw_series)]

        self.train_localizer_data = self.localizer_data[self.localizer_data['SeriesInstanceUID'].isin(train_series)]
        self.val_localizer_data = self.localizer_data[self.localizer_data['SeriesInstanceUID'].isin(val_series)]
        self.raw_localizer_data = self.localizer_data[self.localizer_data['SeriesInstanceUID'].isin(raw_series)]

        diagnosis_cols = slice(4, -1)
        assert self.train_data.columns[diagnosis_cols].tolist() == CLASS_NAMES
        self.train_class_probs = self.train_data.iloc[:, diagnosis_cols].mean(axis=0).tolist()

    def setup(self, stage: str):
        processor = ImageProcessor(
            image_size=self.image_size,
            num_slices=self.num_slices,
            image_interpolation=self.image_interpolation,
            volume_interpolation=self.volume_interpolation,
        )
        series_loader = SeriesLoader(
            orientation_eps_deg=self.orientation_eps_deg,
            max_misoriented=self.max_misoriented,
            rescale_values=self.rescale_values,
            debug=self.debug,
        )
        volume_processor = VolumeProcessor(
            processor=processor,
            crop_expansion=self.crop_expansion,
            volume_padding=self.volume_padding,
        )
        progress = rank_zero_only(lambda: True, False)()

        if stage == 'fit':
            affine_sampler = AffineSampler(
                xflip_prob=self.xflip_prob,
                yflip_prob=self.yflip_prob,
                zflip_prob=self.zflip_prob,
                xscale_range=self.xscale_range,
                yscale_range=self.yscale_range,
                zscale_range=self.zscale_range,
                xrotate_range=self.xrotate_range,
                yrotate_range=self.yrotate_range,
                zrotate_range=self.zrotate_range,
                xtranslate_range=self.xtranslate_range,
                ytranslate_range=self.ytranslate_range,
                ztranslate_range=self.ztranslate_range,
            )
            intensity_transform = IntensityTransform(
                brightness_range=self.brightness_range,
                contrast_range=self.contrast_range,
                log_gamma_range=self.log_gamma_range,
                bias_field_first=self.bias_field_first,
                bias_field_order=self.bias_field_order,
                bias_field_range=self.bias_field_range,
                blur_sigma=0,
                noise_sigma=self.noise_sigma,
                slicewise=self.slicewise_transform,
            )

            self.train_dataset = VolumeDataset(
                name='train',
                data=self.train_data,
                bbox_data=self.train_bbox_data,
                localizer_data=self.train_localizer_data,
                dataset_path=self.dataset_path,
                processor=processor,
                series_loader=series_loader,
                volume_processor=volume_processor,
                value_clipping=self.value_clipping,
                value_masking=self.value_masking,
                zscore_normalizer=self.zscore_normalizer,
                affine_sampler=affine_sampler,
                intensity_transform=intensity_transform,
                cuda_transforms=self.cuda_transforms,
                cache_read_path=self.cache_read_path,
                cache_write_path=self.cache_write_path,
                h5_zstd_clevel=self.h5_zstd_clevel,
                mem_caching=self.mem_caching,
                preload=self.preload,
                recache=self.recache,
                num_workers=self.num_workers,
                debug=self.debug,
                progress=progress,
                extra_metadata=self.extra_metadata,
            )

        if stage in ['fit', 'validate']:
            self.val_dataset = VolumeDataset(
                name='val',
                data=self.val_data,
                bbox_data=self.val_bbox_data,
                localizer_data=self.val_localizer_data,
                dataset_path=self.dataset_path,
                processor=processor,
                series_loader=series_loader,
                volume_processor=volume_processor,
                value_clipping=self.value_clipping,
                value_masking=self.value_masking,
                zscore_normalizer=self.zscore_normalizer,
                affine_sampler=None,
                intensity_transform=None,
                cuda_transforms=self.cuda_transforms,
                cache_read_path=self.cache_read_path,
                cache_write_path=self.cache_write_path,
                h5_zstd_clevel=self.h5_zstd_clevel,
                mem_caching=self.mem_caching,
                preload=self.preload,
                recache=self.recache,
                num_workers=self.num_workers,
                debug=self.debug,
                progress=progress,
                extra_metadata=self.extra_metadata,
            )

        if stage == 'raw':
            # custom stage
            self.raw_dataset = VolumeDataset(
                name='raw',
                data=self.raw_data,
                bbox_data=self.raw_bbox_data,
                localizer_data=self.raw_localizer_data,
                dataset_path=self.dataset_path,
                processor=processor,
                series_loader=series_loader,
                volume_processor=volume_processor,
                value_clipping=self.value_clipping,
                value_masking=self.value_masking,
                zscore_normalizer=self.zscore_normalizer,
                affine_sampler=None,
                intensity_transform=None,
                cuda_transforms=self.cuda_transforms,
                cache_read_path=self.cache_read_path,
                cache_write_path=self.cache_write_path,
                h5_zstd_clevel=self.h5_zstd_clevel,
                mem_caching=self.mem_caching,
                preload=self.preload,
                recache=self.recache,
                num_workers=self.num_workers,
                debug=self.debug,
                progress=progress,
                extra_metadata=self.extra_metadata,
            )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            drop_last=True,
            generator=torch.Generator().manual_seed(self.dataset_seed),
            pin_memory=torch.cuda.is_available(),
            persistent_workers=(self.num_workers > 0),
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            drop_last=False,
            generator=None,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=(self.num_workers > 0),
        )

    def raw_dataloader(self):
        return DataLoader(
            self.raw_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            drop_last=False,
            generator=None,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=(self.num_workers > 0),
        )
