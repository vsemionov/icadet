# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

import torch
import torch.nn as nn
import torch.optim as optim

import pytorch_lightning as pl
from pytorch_lightning.utilities import rank_zero_only

from ..resnet import ResNet
from ..training import param_groups, cosine_warmup_lr
from ..specs import MODALITY_NAMES
from .proj import VolumeProjector
from .metric import IOU3D
from .tta import TTALocator
from . import conf


class COWLocator(pl.LightningModule):
    def __init__(
            self,
            planes_per_group: int = conf.PLANES_PER_GROUP,
            layer_sizes: list[int] = conf.LAYER_SIZES,
            norm_class: type[nn.Module] = conf.NORM_CLASS,
            zero_init_residual: bool = conf.ZERO_INIT_RESIDUAL,
            dropout: float = conf.DROPOUT,

            loss_delta: float = conf.LOSS_DELTA,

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
            ndim=2,
            groups=3,
            group_size=VolumeProjector.GROUP_SIZE,
            planes_per_group=planes_per_group,
            layer_sizes=layer_sizes,
            norm_class=norm_class,
            out_shape=(3, 2),
            zero_init_residual=zero_init_residual,
            dropout=dropout,
        )
        self.norm_class = norm_class

        self.loss_func = nn.HuberLoss(delta=loss_delta)

        self.train_iou = IOU3D(num_modalities=len(MODALITY_NAMES))
        self.val_iou = IOU3D(num_modalities=len(MODALITY_NAMES))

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

    def forward(self, x: torch.Tensor):
        return self.model(x)

    def loss(self, preds: torch.Tensor, targets: torch.Tensor):
        return self.loss_func(preds, targets)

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

    def _step(self, batch, metric):
        x, targets, meta = batch

        preds = self(x)
        loss = self.loss(preds, targets)

        metric.update(preds, targets, meta['modality'])

        return loss

    def training_step(self, batch, batch_idx):
        loss = self._step(batch, self.train_iou)
        self.log('train_loss_step', loss, prog_bar=True)
        self.log('train_loss_epoch', loss, on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self._step(batch, self.val_iou)
        self.log('val_loss', loss, sync_dist=True)
        return loss

    def predict_step(self, batch, batch_idx):
        x = batch[0]
        return self(x)

    def on_train_epoch_end(self):
        iou_micro, _, _ = self.train_iou.compute()
        self.log('train_iou', iou_micro, sync_dist=True)
        self.train_iou.reset()

    def on_validation_epoch_end(self):
        iou_micro, iou_macro, mod_ious = self.val_iou.compute()

        self.log('val_iou', iou_micro, sync_dist=True)

        if self.verbose or self.trainer.state.fn == 'validate':
            self._print_ious(iou_micro, iou_macro, mod_ious)

        self.val_iou.reset()

    @staticmethod
    @rank_zero_only
    def _print_ious(iou_micro, iou_macro, mod_ious):
        print(f'IoU (micro): {iou_micro.item()}')
        print(f'IoU (macro): {iou_macro.item()}')
        for idx, modality in enumerate(MODALITY_NAMES):
            print(f' * {modality}: {mod_ious[idx].item()}')

    @property
    def tta(self):
        return isinstance(self.model, TTALocator)

    @tta.setter
    def tta(self, tta: bool):
        if tta != self.tta:
            if tta:
                self.model = TTALocator(
                    model=self.model,
                    xflip=self.tta_xflip,
                    yflip=self.tta_yflip,
                    zflip=self.tta_zflip,
                    brightness=self.tta_brightness,
                    contrast=self.tta_contrast,
                )
            else:
                self.model = self.model.model
