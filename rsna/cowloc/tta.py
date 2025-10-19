# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

import torch
import torch.nn as nn


class TTALocator(nn.Module):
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

        self.xflip = xflip
        self.yflip = yflip
        self.zflip = zflip

        self.brightness = brightness
        self.contrast = contrast

    def forward(self, inputs):
        if self.training:
            return self.model(inputs)

        group_size = inputs.shape[1] // 3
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

                            augmented = inputs.clone()

                            for group in range(3):
                                slc = slice(group * group_size, (group + 1) * group_size)
                                images = augmented[:, slc]

                                mask = [flips[dim] for dim in range(3) if dim != group]
                                dims = torch.arange(2, 4)[mask].tolist()
                                if dims:
                                    images = images.flip(dims=dims)

                                augmented[:, slc] = images

                            # caution: in z-space; not equivalent to torchvision
                            if brightness != 1:
                                augmented += brightness - 1
                            if contrast != 1:
                                means = augmented.mean(dim=[2, 3], keepdims=True)
                                augmented -= means
                                augmented *= contrast
                                augmented += means

                            preds = self.model(augmented)
                            preds[:, flips[::-1], 0] = 1 - preds[:, flips[::-1], 0]
                            all_preds.append(preds)

        all_preds = torch.stack(all_preds)
        preds = all_preds.mean(dim=0)
        return preds
