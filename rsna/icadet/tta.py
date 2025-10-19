# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

import torch
import torch.nn as nn

from .transforms import TargetTransformer


class TTADetector(nn.Module):
    def __init__(
            self,

            model: nn.Module,

            xflip: bool = True,
            yflip: bool = False,
            zflip: bool = False,

            brightness: float = 0,
            contrast: float = 0,
    ):
        super().__init__()

        self.train(model.training)
        self.model = model

        self.target_transformer = TargetTransformer()

        self.xflip = xflip
        self.yflip = yflip
        self.zflip = zflip

        self.brightness = brightness
        self.contrast = contrast

    def forward(self, inputs):
        if self.training:
            return self.model(inputs)

        all_preds = []

        for zflip in range(self.zflip + 1):
            for yflip in range(self.yflip + 1):
                for xflip in range(self.xflip + 1):
                    flips = [bool(f) for f in [zflip, yflip, xflip]]

                    for brightness in {1, 1 - self.brightness, 1 + self.brightness}:
                        for contrast in {1, 1 - self.contrast, 1 + self.contrast}:
                            if not any(flips) and brightness == contrast == 1:
                                preds = self.model(inputs)
                                all_preds.append(preds)
                                continue

                            volumes = inputs.clone()

                            dims = torch.arange(2, 5)[flips].tolist()
                            if dims:
                                volumes = volumes.flip(dims)

                            # caution: in z-space; not equivalent to torchvision
                            if brightness != 1:
                                volumes += brightness - 1
                            if contrast != 1:
                                means = volumes.mean(dim=[1, 2, 3, 4], keepdims=True)
                                volumes -= means
                                volumes *= contrast
                                volumes += means

                            preds = self.model(volumes)
                            preds = self.target_transformer(preds, flips[2])
                            all_preds.append(preds)

        all_preds = torch.stack(all_preds)
        preds = all_preds.sigmoid().mean(dim=0).logit()
        return preds
