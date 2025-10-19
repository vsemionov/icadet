# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

import torch
import torch.nn as nn

import pytorch_lightning as pl


class ModelEnsemble(pl.LightningModule):
    def __init__(self, models: list[nn.Module], is_classifier: bool = False):
        super().__init__()

        self.models = nn.ModuleList(models)
        self.is_classifier = is_classifier

    def forward(self, x):
        preds = [model(x) for model in self.models]
        preds = torch.stack(preds)
        if self.is_classifier:
            y = preds.sigmoid().mean(dim=0).logit()
        else:
            y = preds.mean(dim=0)
        return y

    def predict_step(self, batch, batch_idx):
        x = batch[0]
        return self(x)
