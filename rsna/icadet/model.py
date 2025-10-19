# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import torchvision.ops as ops

import pytorch_lightning as pl
from pytorch_lightning.utilities import rank_zero_only

from torchmetrics import MetricCollection

import pandas as pd

from ..resnet import ResNet
from ..training import param_groups, cosine_warmup_lr
from ..specs import ALL_CLASS_NAMES, ALL_CLASS_WEIGHTS, MODALITY_NAMES
from .metric import WeightedAUROC
from .tta import TTADetector
from . import conf


class ICADetector(pl.LightningModule):
    def __init__(
            self,
            num_planes: int = conf.NUM_PLANES,
            layer_sizes: list[int] = conf.LAYER_SIZES,
            norm_class: type[nn.Module] = conf.NORM_CLASS,
            zero_init_residual: bool = conf.ZERO_INIT_RESIDUAL,
            dropout: float = conf.DROPOUT,

            loss_alpha: float = conf.LOSS_ALPHA,
            loss_gamma: float = conf.LOSS_GAMMA,

            class_probs: list[float] = None,

            mask_diagnosis: bool = conf.MASK_DIAGNOSIS,
            predict_full_diagnosis: bool = conf.PREDICT_FULL_DIAGNOSIS,

            metric_bootstraps: int = conf.METRIC_BOOTSTRAPS,
            metric_alpha: float = conf.METRIC_ALPHA,

            lr: float = conf.LR,
            end_lr: float = conf.END_LR,
            opt_betas: tuple[float, float] = conf.OPT_BETAS,
            weight_decay: float = conf.WEIGHT_DECAY,

            max_epochs: int = conf.MAX_EPOCHS,
            warmup_epochs: int = conf.WARMUP_EPOCHS,

            tta_xflip: bool = conf.TTA_XFLIP,
            tta_yflip: bool = conf.TTA_YFLIP,
            tta_zflip: bool = conf.TTA_ZFLIP,
            tta_brightness: float = conf.TTA_BRIGHTNESS,
            tta_contrast: float = conf.TTA_CONTRAST,

            verbose: bool = conf.VERBOSE,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.model = ResNet(
            ndim=3,
            groups=1,
            group_size=1,
            planes_per_group=num_planes,
            layer_sizes=layer_sizes,
            norm_class=norm_class,
            out_shape=(len(ALL_CLASS_WEIGHTS) - 1,),
            zero_init_residual=zero_init_residual,
            dropout=dropout,
        )
        self.norm_class = norm_class

        self.loss_alpha = loss_alpha
        self.loss_gamma = loss_gamma

        pos_weight = torch.tensor([(1 - p) / p for p in class_probs]) if class_probs else None
        self.register_buffer('pos_weight', pos_weight)
        self.pos_weight: Optional[nn.Buffer]

        self.mask_diagnosis = mask_diagnosis
        self.predict_full_diagnosis = predict_full_diagnosis

        # global AUROCs compare predictions to diagnoses over full (uncropped) volumes
        self.train_auroc = WeightedAUROC(ALL_CLASS_WEIGHTS)
        self.train_gauroc = WeightedAUROC(ALL_CLASS_WEIGHTS)

        self.val_auroc = self._metric_collection(metric_bootstraps, metric_alpha)
        self.val_gauroc = self._metric_collection(metric_bootstraps, metric_alpha)

        self.lr = lr
        self.end_lr = end_lr
        self.opt_betas = opt_betas
        self.weight_decay = weight_decay

        self.max_epochs = max_epochs
        self.warmup_epochs = warmup_epochs

        self.tta_xflip = tta_xflip
        self.tta_yflip = tta_yflip
        self.tta_zflip = tta_zflip
        self.tta_brightness = tta_brightness
        self.tta_contrast = tta_contrast

        self.verbose = verbose

    @staticmethod
    def _metric_collection(bootstraps: int, alpha: float):
        metrics = {'all': WeightedAUROC(ALL_CLASS_WEIGHTS, bootstraps=bootstraps, alpha=alpha)}

        for modality in range(len(MODALITY_NAMES)):
            metrics[str(modality)] = WeightedAUROC(ALL_CLASS_WEIGHTS, modality=modality, ignore_warnings=True)

        collection = MetricCollection(metrics, compute_groups=False)
        return collection

    def forward(self, x: torch.Tensor):
        return self.model(x)

    @classmethod
    def postprocess(cls, preds: torch.Tensor):
        scores = preds.detach().sigmoid()
        scores = cls._with_aggregate(scores)
        return scores

    @staticmethod
    def _with_aggregate(y: torch.Tensor):
        agg = y.max(dim=-1, keepdim=True).values
        out = torch.cat([y, agg], dim=-1)
        return out

    def loss(self, preds: torch.Tensor, targets: torch.Tensor, full_diagnosis: torch.Tensor):
        if self.mask_diagnosis:
            mask = targets == full_diagnosis
            preds = preds[mask]
            targets = targets[mask]

        targets = targets.float()

        if self.loss_gamma > 0:
            loss = ops.sigmoid_focal_loss(
                preds,
                targets,
                alpha=self.loss_alpha,
                gamma=self.loss_gamma,
                reduction='mean',
            )

        else:
            loss = F.binary_cross_entropy_with_logits(preds, targets, pos_weight=self.pos_weight)

        return loss

    def configure_optimizers(self):
        groups = param_groups(self.model, self.norm_class, self.weight_decay)
        optimizer = optim.AdamW(groups, lr=self.lr, betas=self.opt_betas)

        scheduler = cosine_warmup_lr(optimizer, self.warmup_epochs, self.max_epochs, end_factor=(self.end_lr / self.lr))

        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch',
                'frequency': 1,
            },
        }

    def _step(self, batch, metric, gmetric):
        x, targets, meta = batch
        full_diagnosis = meta['full_diagnosis']

        if self.predict_full_diagnosis:
            targets = full_diagnosis

        preds = self(x)
        loss = self.loss(preds, targets, full_diagnosis)

        scores = self.postprocess(preds)
        metric.update(scores, self._with_aggregate(targets), meta['modality'])
        gmetric.update(scores, self._with_aggregate(full_diagnosis), meta['modality'])

        return loss

    def training_step(self, batch, batch_idx):
        loss = self._step(batch, self.train_auroc, self.train_gauroc)
        self.log('train_loss_step', loss, prog_bar=True)
        self.log('train_loss_epoch', loss, on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self._step(batch, self.val_auroc, self.val_gauroc)
        self.log('val_loss', loss, sync_dist=True)
        return loss

    def predict_step(self, batch, batch_idx):
        x = batch[0]
        preds = self(x)
        scores = self.postprocess(preds)
        return scores

    def on_train_epoch_end(self):
        auroc, _, _ = self.train_auroc.compute()
        gauroc, _, _ = self.train_gauroc.compute()

        log_data = {'train_auroc': auroc, 'train_gauroc': gauroc}
        self.log_dict(log_data, sync_dist=True)

        self.train_auroc.reset()
        self.train_gauroc.reset()

    def on_validation_epoch_end(self):
        if not self.trainer.sanity_checking:  # prevents warnings
            aurocs = self.val_auroc.compute()
            gaurocs = self.val_gauroc.compute()

            log_data = {'val_auroc': aurocs['all'][0], 'val_gauroc': gaurocs['all'][0]}
            self.log_dict(log_data, sync_dist=True)

            self._log_cis('val', aurocs, gaurocs)

            if self.verbose or self.trainer.state.fn == 'validate':
                self._print_metrics(aurocs, gaurocs)

        self.val_auroc.reset()
        self.val_gauroc.reset()

    def _log_cis(self, name, aurocs, gaurocs):
        ci, gci = aurocs['all'][2], gaurocs['all'][2]
        log_data = {
            **({
                  f'{name}_auroc_lo': ci[0],
                  f'{name}_auroc_hi': ci[1],
              } if ci is not None else {}),
            **({
                  f'{name}_gauroc_lo': gci[0],
                  f'{name}_gauroc_hi': gci[1],
              } if gci is not None else {}),
        }
        if log_data:
            self.log_dict(log_data, sync_dist=True)

    @staticmethod
    @rank_zero_only
    def _print_metrics(
            aurocs: dict[str, tuple[float, list[float]]],
            gaurocs: dict[str, tuple[float, list[float]]],
    ):
        for name, results in [('Cropped', aurocs), ('Global', gaurocs)]:
            print(f'{name} AUROC:')
            df = pd.DataFrame(
                [
                    [results[key][0], *results[key][1]]
                    for key in ['all'] + [str(m) for m in range(len(MODALITY_NAMES))]
                ],
                index=pd.Index(['All'] + MODALITY_NAMES, name='Modality'),
                columns=['Weighted', *[''.join([s[0] for s in name.split()]) for name in ALL_CLASS_NAMES]],
            )
            print(df.map(lambda x: f'{x * 100:.1f}'))

    @property
    def tta(self):
        return isinstance(self.model, TTADetector)

    @tta.setter
    def tta(self, tta: bool):
        if tta != self.tta:
            if tta:
                self.model = TTADetector(
                    model=self.model,
                    xflip=self.tta_xflip,
                    yflip=self.tta_yflip,
                    zflip=self.tta_zflip,
                    brightness=self.tta_brightness,
                    contrast=self.tta_contrast,
                )
            else:
                self.model = self.model.model
