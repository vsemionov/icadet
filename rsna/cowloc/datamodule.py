# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

from pathlib import Path

import pandas as pd

from sklearn.model_selection import StratifiedKFold, train_test_split

import torch
from torch.utils.data import DataLoader

import pytorch_lightning as pl
from pytorch_lightning.utilities import rank_zero_warn

from ..image import ImageProcessor
from ..dicom import SeriesLoader
from ..transforms import IntensityTransform
from .proj import VolumeProjector
from .mask import MaskLoader
from .transforms import RandomAffine
from .dataset import ProjectionDataset
from . import conf


class COWLocatorDataModule(pl.LightningDataModule):
    def __init__(
            self,

            dataset_path: Path,
            dataset_version: int = conf.DATASET_VERSION,

            cache_read_path: Path | list[Path] = None,
            cache_write_path: Path = None,
            mem_caching: bool = False,

            val_size: float = conf.VAL_SIZE,
            data_fold: int = conf.DATA_FOLD,
            dataset_seed: int = conf.DATASET_SEED,
            dataloader_seed: int = conf.DATALOADER_SEED,

            image_size: int = conf.IMAGE_SIZE,
            num_slices: int = conf.NUM_SLICES,

            image_interpolation: int = conf.IMAGE_INTERPOLATION,
            volume_interpolation: str = conf.VOLUME_INTERPOLATION,
            border_mode: int = conf.BORDER_MODE,

            orientation_eps_deg: float = conf.ORIENTATION_EPS_DEG,
            max_misoriented: int = conf.MAX_MISORIENTED,

            seg_major_eps: float = conf.SEG_MAJOR_EPS,
            seg_major_n: int = conf.SEG_MAJOR_N,

            rescale_values: bool = conf.RESCALE_VALUES,
            value_clipping_vol: dict = conf.VALUE_CLIPPING_VOL,
            value_clipping_proj: dict = conf.VALUE_CLIPPING_PROJ,
            value_masking: dict = conf.VALUE_MASKING,
            proj_channels: dict = conf.PROJ_CHANNELS,
            zscore_normalizer: dict = conf.ZSCORE_NORMALIZER,

            xflip_prob: float = conf.XFLIP_PROB,
            yflip_prob: float = conf.YFLIP_PROB,
            zflip_prob: float = conf.ZFLIP_PROB,
            xscale_range: tuple[float, float] = conf.XSCALE_RANGE,
            yscale_range: tuple[float, float] = conf.YSCALE_RANGE,
            zscale_range: tuple[float, float] = conf.ZSCALE_RANGE,
            xtranslate_range: tuple[float, float] = conf.XTRANSLATE_RANGE,
            ytranslate_range: tuple[float, float] = conf.YTRANSLATE_RANGE,
            ztranslate_range: tuple[float, float] = conf.ZTRANSLATE_RANGE,
            brightness_range: tuple[float, float] = conf.BRIGHTNESS_RANGE,
            contrast_range: tuple[float, float] = conf.CONTRAST_RANGE,
            log_gamma_range: tuple[float, float] = conf.LOG_GAMMA_RANGE,
            bias_field_first: bool = conf.BIAS_FIELD_FIRST,
            bias_field_order: int = conf.BIAS_FIELD_ORDER,
            bias_field_range: tuple[float, float] | dict = conf.BIAS_FIELD_RANGE,
            blur_sigma: float = conf.BLUR_SIGMA,
            noise_sigma: float = conf.NOISE_SIGMA,
            groupwise_transform: bool = conf.GROUPWISE_TRANSFORM,

            batch_size: int = conf.BATCH_SIZE,
            num_workers: int = conf.NUM_WORKERS,

            debug: bool = conf.DEBUG,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.dataset_path = dataset_path
        self.dataset_version = dataset_version

        self.cache_read_path = cache_read_path
        self.cache_write_path = cache_write_path
        self.mem_caching = mem_caching

        self.val_size = val_size
        self.data_fold = data_fold
        self.dataset_seed = dataset_seed
        self.dataloader_seed = dataloader_seed

        self.image_size = image_size
        self.num_slices = num_slices

        self.image_interpolation = image_interpolation
        self.volume_interpolation = volume_interpolation
        self.border_mode = border_mode

        self.orientation_eps_deg = orientation_eps_deg
        self.max_misoriented = max_misoriented

        self.seg_major_eps = seg_major_eps
        self.seg_major_n = seg_major_n

        self.rescale_values = rescale_values
        self.value_clipping_vol = value_clipping_vol
        self.value_clipping_proj = value_clipping_proj
        self.value_masking = value_masking
        self.proj_channels = proj_channels
        self.zscore_normalizer = zscore_normalizer

        self.xflip_prob = xflip_prob
        self.yflip_prob = yflip_prob
        self.zflip_prob = zflip_prob
        self.xscale_range = xscale_range
        self.yscale_range = yscale_range
        self.zscale_range = zscale_range
        self.xtranslate_range = xtranslate_range
        self.ytranslate_range = ytranslate_range
        self.ztranslate_range = ztranslate_range
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.log_gamma_range = log_gamma_range
        self.bias_field_first = bias_field_first
        self.bias_field_order = bias_field_order
        self.bias_field_range = bias_field_range
        self.blur_sigma = blur_sigma
        self.noise_sigma = noise_sigma
        self.groupwise_transform = groupwise_transform

        self.batch_size = batch_size
        self.num_workers = num_workers

        self.debug = debug

        self._prepare_metadata()

    def _prepare_metadata(self):
        avail_series = set(f.name for f in (self.dataset_path / 'series').glob('*') if f.is_dir())

        if self.dataset_version == 1:
            avail_masks = set(f.name for f in (self.dataset_path / 'segmentations').glob(f'*') if f.is_dir())
        else:
            msuf = '_cowseg.nii'
            avail_masks = set(f.name[:-len(msuf)] for f in (self.dataset_path / 'segmentations').glob(f'*{msuf}'))

        self.all_data = pd.read_csv(self.dataset_path / 'train.csv')

        self.raw_data = self.all_data[self.all_data['SeriesInstanceUID'].isin(avail_series & avail_masks)]
        assert len(self.raw_data) == (178 if self.dataset_version == 1 else 177)

        self.labeled_data = self.raw_data[
            ~self.raw_data['SeriesInstanceUID'].isin(conf.CORRUPTED_SERIES | conf.CORRUPTED_MASKS)
        ]

        self.unlabeled_data = self.all_data[self.all_data['SeriesInstanceUID'].isin(avail_series)]
        if len(self.unlabeled_data) < len(self.all_data):
            num_missing = len(self.all_data) - len(self.unlabeled_data)
            rank_zero_warn(f'Incomplete unlabeled data ({num_missing} series missing)')
        self.unlabeled_data = self.unlabeled_data[
            ~self.unlabeled_data['SeriesInstanceUID'].isin(set(self.labeled_data['SeriesInstanceUID']))
        ]

        stratify_col = 'Modality'
        if self.data_fold is None:
            self.train_data, self.val_data = train_test_split(
                self.labeled_data,
                test_size=self.val_size,
                stratify=self.labeled_data[stratify_col],
                shuffle=True,
                random_state=self.dataset_seed,
            )
        else:
            n_splits = round(1 / self.val_size)
            assert n_splits == 1 / self.val_size
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.dataset_seed)
            folds = skf.split(self.labeled_data, self.labeled_data[stratify_col])
            train_idxs, val_idxs = list(folds)[self.data_fold]
            self.train_data, self.val_data = self.labeled_data.iloc[train_idxs], self.labeled_data.iloc[val_idxs]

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
        mask_loader = MaskLoader(
            dataset_path=self.dataset_path,
            dataset_version=self.dataset_version,
            processor=processor,
            seg_major_eps=self.seg_major_eps,
            seg_major_n=self.seg_major_n,
            transposed_masks=conf.TRANSPOSED_MASKS,
            debug=self.debug,
        )
        projector = VolumeProjector(processor=processor)

        if stage == 'fit':
            random_affine = RandomAffine(
                image_interpolation=self.image_interpolation,
                border_mode=self.border_mode,
                xflip_prob=self.xflip_prob,
                yflip_prob=self.yflip_prob,
                zflip_prob=self.zflip_prob,
                xscale_range=self.xscale_range,
                yscale_range=self.yscale_range,
                zscale_range=self.zscale_range,
                xtranslate_range=self.xtranslate_range,
                ytranslate_range=self.ytranslate_range,
                ztranslate_range=self.ztranslate_range,
            )
            intensity_transform = IntensityTransform(
                brightness_range=self.brightness_range,
                contrast_range=self.contrast_range,
                log_gamma_range=self.log_gamma_range,
                blur_sigma=self.blur_sigma,
                bias_field_first=self.bias_field_first,
                bias_field_order=self.bias_field_order,
                bias_field_range=self.bias_field_range,
                noise_sigma=self.noise_sigma,
                groupwise=self.groupwise_transform,
            )

            self.train_dataset = ProjectionDataset(
                data=self.train_data,
                dataset_path=self.dataset_path,
                processor=processor,
                series_loader=series_loader,
                mask_loader=mask_loader,
                projector=projector,
                value_clipping_vol=self.value_clipping_vol,
                value_clipping_proj=self.value_clipping_proj,
                value_masking=self.value_masking,
                proj_channels=self.proj_channels,
                zscore_normalizer=self.zscore_normalizer,
                random_affine=random_affine,
                intensity_transform=intensity_transform,
                has_targets=True,
                cache_read_path=self.cache_read_path,
                cache_write_path=self.cache_write_path,
                mem_caching=self.mem_caching,
            )

        if stage in ['fit', 'validate']:
            self.val_dataset = ProjectionDataset(
                data=self.val_data,
                dataset_path=self.dataset_path,
                processor=processor,
                series_loader=series_loader,
                mask_loader=mask_loader,
                projector=projector,
                value_clipping_vol=self.value_clipping_vol,
                value_clipping_proj=self.value_clipping_proj,
                value_masking=self.value_masking,
                proj_channels=self.proj_channels,
                zscore_normalizer=self.zscore_normalizer,
                random_affine=None,
                intensity_transform=None,
                has_targets=True,
                cache_read_path=self.cache_read_path,
                cache_write_path=self.cache_write_path,
                mem_caching=self.mem_caching,
            )

        if stage == 'predict':
            self.predict_dataset = ProjectionDataset(
                data=self.unlabeled_data,
                dataset_path=self.dataset_path,
                processor=processor,
                series_loader=series_loader,
                mask_loader=mask_loader,
                projector=projector,
                value_clipping_vol=self.value_clipping_vol,
                value_clipping_proj=self.value_clipping_proj,
                value_masking=self.value_masking,
                proj_channels=self.proj_channels,
                zscore_normalizer=self.zscore_normalizer,
                random_affine=None,
                intensity_transform=None,
                has_targets=False,
                cache_read_path=self.cache_read_path,
                cache_write_path=self.cache_write_path,
                mem_caching=self.mem_caching,
            )

        if stage == 'raw':
            # custom stage
            self.raw_dataset = ProjectionDataset(
                data=self.raw_data,
                dataset_path=self.dataset_path,
                processor=processor,
                series_loader=series_loader,
                mask_loader=mask_loader,
                projector=projector,
                value_clipping_vol=self.value_clipping_vol,
                value_clipping_proj=self.value_clipping_proj,
                value_masking=self.value_masking,
                proj_channels=self.proj_channels,
                zscore_normalizer=self.zscore_normalizer,
                random_affine=None,
                intensity_transform=None,
                has_targets=True,
                cache_read_path=self.cache_read_path,
                cache_write_path=self.cache_write_path,
                mem_caching=self.mem_caching,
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
            persistent_workers=True,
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

    def predict_dataloader(self):
        return DataLoader(
            self.predict_dataset,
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
