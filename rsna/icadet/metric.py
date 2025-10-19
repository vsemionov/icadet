# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

import sys
import math
import warnings

import numpy as np
from sklearn.metrics import roc_auc_score

import torch
from torchmetrics import Metric
from torchmetrics.classification import MultilabelAUROC
from torchmetrics.utilities import dim_zero_cat


class WeightedAUROC(Metric):
    is_differentiable = False
    higher_is_better = True
    full_state_update = False

    def __init__(
            self,
            class_weights: list[float],
            modality: int = None,

            bootstraps: int = 0,
            alpha: float = 0.05,
            random_seed: int = 0,

            ignore_warnings: bool = False,
    ):
        super().__init__()

        self.class_weights = class_weights
        self.modality = modality

        self.bootstraps = bootstraps
        self.alpha = alpha

        self.ignore_warnings = ignore_warnings

        self._generator = np.random.RandomState(random_seed)

        self.add_state('preds', default=[], dist_reduce_fx='cat')
        self.add_state('targets', default=[], dist_reduce_fx='cat')

    def update(self, preds: torch.Tensor, targets: torch.Tensor, modality: torch.Tensor):
        preds, targets = preds.detach(), targets.detach()

        if self.modality is not None:
            mask = modality == self.modality
            preds, targets = preds[mask], targets[mask]

        self.preds.append(preds)
        self.targets.append(targets)

    def compute(self):
        preds = dim_zero_cat(self.preds)
        targets = dim_zero_cat(self.targets)

        y_true = targets.cpu().numpy()
        y_pred = preds.float().cpu().numpy().astype(np.float64)  # .float() prevents errors with bf16-mixed precision

        try:
            with warnings.catch_warnings():
                if self.ignore_warnings:
                    warnings.simplefilter('ignore')

                auc, aucs = weighted_multilabel_auc(y_true, y_pred, self.class_weights)
                auc, aucs = auc.item(), aucs.tolist()

        except ValueError as ex:
            # can happen in dev mode, when a single class is present for some labels
            # note: newer sklearn versions don't throw, but warn and return (sparse) nans
            if not self.ignore_warnings:
                print(ex, file=sys.stderr)
            auc, aucs = float('nan'), [float('nan')] * len(self.class_weights)

        ci = None
        if self.bootstraps > 0:
            ci = self._bootstrap_ci(y_true, y_pred)
            if any(math.isnan(v) for v in ci):
                warnings.warn('Warning: undefined bootstrap CI due to single-class label(s)')

        return auc, aucs, ci

    def _bootstrap_ci(self, y_true: np.ndarray, y_pred: np.ndarray):
        n = len(y_true)
        boot_aucs = []
        indices = np.arange(n)
        for _ in range(self.bootstraps):
            sample = self._generator.choice(indices, size=n, replace=True)
            y_true_sample = y_true[sample]
            y_true_sample_sum = y_true_sample.sum(axis=0)
            if (y_true_sample_sum == 0).any() or (y_true_sample_sum == 1).any():
                continue
            y_pred_sample = y_pred[sample]
            auc_sample, _ = weighted_multilabel_auc(y_true_sample, y_pred_sample, self.class_weights)
            boot_aucs.append(auc_sample)

        if not boot_aucs:
            return float('nan'), float('nan')

        percentiles = [self.alpha * 100 / 2, (1 - self.alpha) * 100 / 2]
        ci = np.percentile(boot_aucs, percentiles).tolist()
        return ci


class NativeWeightedAUROC(MultilabelAUROC):
    # this produces slightly different results from sklearn

    def __init__(self, class_weights: list[float], modality: int = None):
        super().__init__(num_labels=len(class_weights), average=None)

        self.class_weights = class_weights
        self.modality = modality

    def update(self, preds: torch.Tensor, targets: torch.Tensor, modality: torch.Tensor):
        preds, targets = preds.detach(), targets.detach()

        if self.modality is not None:
            mask = modality == self.modality
            preds, targets = preds[mask], targets[mask]

        super().update(preds, targets)

    def compute(self):
        with warnings.catch_warnings():
            if self.ignore_warnings:
                warnings.simplefilter('ignore')

            aucs = super().compute()
            class_weights = torch.tensor(self.class_weights, device=aucs.device)
            auc = (aucs * class_weights).sum() / class_weights.sum()
            return auc.item(), aucs.tolist()




def weighted_multilabel_auc(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    class_weights: list[float] = None,
):
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)
    n_classes = y_true.shape[1]

    individual_aucs = roc_auc_score(y_true, y_scores, average=None)

    if class_weights is None:
        weights_array = np.ones(n_classes)
    else:
        weights_array = np.asarray(class_weights)

    if len(weights_array) != n_classes:
        raise ValueError(
            f'Number of weights ({len(weights_array)}) must match '
            f'number of classes ({n_classes})'
        )

    if np.any(weights_array < 0):
        raise ValueError('All class weights must be non-negative')

    if np.sum(weights_array) == 0:
        raise ValueError('At least one class weight must be positive')

    weights_array = weights_array / np.sum(weights_array)

    return np.sum(individual_aucs * weights_array), individual_aucs
