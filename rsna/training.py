# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

import math

from torch import nn
from torch import optim
from torch.optim.swa_utils import get_ema_multi_avg_fn
from torch.optim.lr_scheduler import LambdaLR

import pytorch_lightning as pl

from .lib.weight_averaging import WeightAveraging


class ModelEMA(WeightAveraging):
    def __init__(self, decay: float = 0.99, warmup_epochs: int = 0, **kwargs):
        multi_avg_fn = get_ema_multi_avg_fn(decay)
        super().__init__(use_buffers=True, multi_avg_fn=multi_avg_fn, **kwargs)

        self.warmup_epochs = warmup_epochs
        self._current_epoch = 0

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        super().on_train_epoch_start(trainer, pl_module)
        self._current_epoch = trainer.current_epoch

    def should_update(self, step_idx: int = None, epoch_idx: int = None):
        return self._current_epoch >= max(self.warmup_epochs, 1) and step_idx is not None

    def state_dict(self):
        d = super().state_dict()
        d['_ema_current_epoch'] = self._current_epoch
        return d

    def load_state_dict(self, state_dict: dict):
        super().load_state_dict(state_dict)
        self._current_epoch = state_dict['_ema_current_epoch']


def param_groups(model: nn.Module, norm_class: type[nn.Module], weight_decay: float):
    decay_params = []
    no_decay_params = []
    for m in model.modules():
        for name, p in m.named_parameters(recurse=False):
            if isinstance(m, norm_class) or name == 'bias':
                no_decay_params.append(p)
            else:
                decay_params.append(p)
    groups = [
        {'params': decay_params, 'weight_decay': weight_decay},
        {'params': no_decay_params, 'weight_decay': 0},
    ]
    return groups


def cosine_warmup_lr(
        optimizer: optim.Optimizer,
        warmup_epochs: int,
        total_epochs: int,
        start_factor: float = None,
        end_factor: float = None,
):
    def lr_lambda(current_epoch):
        if current_epoch < warmup_epochs:
            return start_factor + (1 - start_factor) * current_epoch / warmup_epochs

        progress = (current_epoch - warmup_epochs) / (total_epochs - warmup_epochs)
        return end_factor + 0.5 * (1 - end_factor) * (1 + math.cos(math.pi * progress))

    if warmup_epochs:
        start_factor = start_factor or 1 / warmup_epochs
    end_factor = end_factor or 0

    return LambdaLR(optimizer, lr_lambda)
