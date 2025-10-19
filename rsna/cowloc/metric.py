# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

import torch

from torchmetrics import Metric
from torchmetrics.utilities import dim_zero_cat

from .. import boxes


class IOU3D(Metric):
    is_differentiable = False
    higher_is_better = True
    full_state_update = False

    def __init__(self, num_modalities: int):
        super().__init__()

        self.num_modalities = num_modalities

        self.add_state('preds', default=[], dist_reduce_fx='cat')
        self.add_state('targets', default=[], dist_reduce_fx='cat')
        self.add_state('modality', default=[], dist_reduce_fx='cat')

    def update(self, preds: torch.Tensor, targets: torch.Tensor, modality: torch.Tensor):
        self.preds.append(preds)
        self.targets.append(targets)
        self.modality.append(modality)

    def compute(self):
        preds = dim_zero_cat(self.preds)
        targets = dim_zero_cat(self.targets)
        modality = dim_zero_cat(self.modality)

        ious = boxes.iou3d(preds, targets)

        mod_ious = []
        for i in range(self.num_modalities):
            mask = modality == i
            iou = ious[mask].mean() if mask.any() else torch.tensor(-1, device=ious.device)
            mod_ious.append(iou)
        mod_ious = torch.stack(mod_ious)

        iou_micro = ious.mean()
        iou_macro = mod_ious[mod_ious >= 0].mean()

        return iou_micro, iou_macro, mod_ious
