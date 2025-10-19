# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

from pathlib import Path
import itertools

import numpy as np

import torch

from .image import ImageProcessor
from .dicom import SeriesLoader
from .cowloc.proj import VolumeProjector
from .cowloc.model import COWLocator
from .cowloc import conf as cowloc_conf
from .icadet.volume import VolumeProcessor
from .icadet.model import ICADetector
from .icadet import conf as icadet_conf
from .ensemble import ModelEnsemble
from .utils import to_torch


class ModelInference:
    def __init__(
            self,
            cowloc_checkpoint_paths: Path | str | list[Path | str],
            icadet_checkpoint_paths: Path | str | list[Path | str],
            device: torch.device | str = None,
            cowloc_tta: bool = False,
            icadet_tta: bool = False,
            multicrop_offset: float = 0,
            multicrop_reduction: str = 'max',
    ):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.cow_locator = self._load_model(COWLocator, cowloc_checkpoint_paths, False, cowloc_tta, self.device)
        self.ica_detector = self._load_model(ICADetector, icadet_checkpoint_paths, True, icadet_tta, self.device)

        self.multicrop_offset = multicrop_offset
        self.multicrop_reduction = multicrop_reduction

        self.cowloc_processor = ImageProcessor(
            image_size=cowloc_conf.IMAGE_SIZE,
            num_slices=cowloc_conf.NUM_SLICES,
            image_interpolation=cowloc_conf.IMAGE_INTERPOLATION,
            volume_interpolation=cowloc_conf.VOLUME_INTERPOLATION,
        )

        self.icadet_processor = ImageProcessor(
            image_size=icadet_conf.IMAGE_SIZE,
            num_slices=icadet_conf.NUM_SLICES,
            image_interpolation=icadet_conf.IMAGE_INTERPOLATION,
            volume_interpolation=icadet_conf.VOLUME_INTERPOLATION,
        )

        assert cowloc_conf.ORIENTATION_EPS_DEG == icadet_conf.ORIENTATION_EPS_DEG
        assert cowloc_conf.MAX_MISORIENTED == icadet_conf.MAX_MISORIENTED
        assert cowloc_conf.RESCALE_VALUES == icadet_conf.RESCALE_VALUES
        self.series_loader = SeriesLoader(
            orientation_eps_deg=cowloc_conf.ORIENTATION_EPS_DEG,
            max_misoriented=cowloc_conf.MAX_MISORIENTED,
            rescale_values=cowloc_conf.RESCALE_VALUES,
            debug=cowloc_conf.DEBUG,
        )

        self.projector = VolumeProjector(processor=self.cowloc_processor)

        self.volume_processor = VolumeProcessor(
            processor=self.icadet_processor,
            crop_expansion=icadet_conf.CROP_EXPANSION,
            volume_padding=icadet_conf.VOLUME_PADDING,
        )

    def infer(self, series_path: Path | str):
        volume, metadata = self._load_volume(series_path)
        bbox = self._locate_cow(volume, metadata)
        diagnosis = self._detect_ica(volume, metadata, bbox)
        return diagnosis

    @staticmethod
    def _load_model(
            cls: type[COWLocator | ICADetector],
            checkpoint_paths: Path | str | list[Path | str],
            is_classifier: bool,
            tta: bool,
            device: torch.device,
    ):
        checkpoint_paths = checkpoint_paths if isinstance(checkpoint_paths, list) else [checkpoint_paths]

        models = []
        for checkpoint_path in checkpoint_paths:
            model = cls()
            state_dict = torch.load(checkpoint_path)
            model.model.load_state_dict(state_dict)
            model.tta = tta
            models.append(model)

        model = ModelEnsemble(models, is_classifier=is_classifier) if len(models) > 1 else models[0]
        model = model.requires_grad_(False).eval().to(device)
        return model

    def _load_volume(self, series_path: Path | str):
        series_path = Path(series_path)
        volume, metadata = self.series_loader.load_volume(series_path)
        return volume, metadata

    def _locate_cow(self, volume: np.ndarray, metadata: dict):
        rescale_type = metadata['rescale_type']

        volume = self.cowloc_processor.resize_volume(orig := volume)
        if np.may_share_memory(orig, volume):
            volume = volume.copy()

        vol_clipping = cowloc_conf.VALUE_CLIPPING_VOL[rescale_type]
        vol_masking = cowloc_conf.VALUE_MASKING[rescale_type]
        volume = self.cowloc_processor.split_volume(volume, vol_clipping, vol_masking, scale=None)

        proj_channels = cowloc_conf.PROJ_CHANNELS[rescale_type]
        proj_clipping = cowloc_conf.VALUE_CLIPPING_PROJ[rescale_type]
        proj = self.projector.project(volume, proj_channels, value_clipping=proj_clipping)

        proj = torch.from_numpy(proj)

        config = cowloc_conf.ZSCORE_NORMALIZER[rescale_type]
        self._zscore(proj, self.cowloc_processor, config)

        proj = proj.to(device=self.device).unsqueeze(0)

        bbox = self.cow_locator(proj)
        bbox = bbox.squeeze(0).cpu().numpy()
        return bbox

    def _detect_ica(self, volume: np.ndarray, metadata: dict, bbox: np.ndarray):
        offset_multipliers = [(0, 0, 0)]
        if self.multicrop_offset:
            tta_multipliers = itertools.product((-1, 1), (-1, 1), (-1, 1))
            offset_multipliers += list(tta_multipliers)

        diagnoses = []
        for zmul, ymul, xmul in offset_multipliers:
            tta_bbox = bbox.copy()
            rel_offset = self.multicrop_offset * np.array([xmul, ymul, zmul])
            tta_bbox[:, 0] += rel_offset * tta_bbox[:, 1]

            tta_diagnosis = self._predict_ica(volume, metadata, tta_bbox)
            diagnoses.append(tta_diagnosis)

        diagnoses = torch.cat(diagnoses)
        if self.multicrop_reduction == 'max':
            diagnosis = diagnoses.max(dim=0, keepdim=True).values
        elif self.multicrop_reduction == 'mean':
            diagnosis = diagnoses.mean(dim=0, keepdim=True)
        else:
            assert False

        diagnosis = ICADetector.postprocess(diagnosis)
        diagnosis = diagnosis.squeeze(0).cpu().numpy()
        return diagnosis

    def _predict_ica(self, volume: np.ndarray, metadata: dict, bbox: np.ndarray):
        rescale_type = metadata['rescale_type']

        metadata = metadata.copy()
        crop, metadata = self.volume_processor.crop(volume, metadata, bbox)
        crop = crop.copy()

        value_clipping = icadet_conf.VALUE_CLIPPING[rescale_type]
        value_masking = icadet_conf.VALUE_MASKING[rescale_type]
        crop = self.icadet_processor.split_volume(crop, value_clipping, value_masking)

        inputs, metadata = self.volume_processor.process(crop, metadata)

        inputs = to_torch(inputs)

        config = icadet_conf.ZSCORE_NORMALIZER[rescale_type]
        self._zscore(inputs, self.icadet_processor, config)

        inputs = inputs.to(device=self.device).unsqueeze(0)

        diagnosis = self.ica_detector(inputs)
        return diagnosis

    def _zscore(
            self,
            x: torch.Tensor,
            processor: ImageProcessor,
            config: tuple[str, tuple[list[float], list[float]]] | None,
    ):
        normalizer, stats = config or (None, None)
        if normalizer is None:
            pass
        elif normalizer == 'dataset':
            stats = tuple(torch.tensor(s, device=x.device) for s in stats)
            processor.zscore_scale(x, stats=stats)
        elif normalizer == 'instance':
            processor.zscore_scale(x)
        else:
            assert False
