# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

from typing import Union

import numpy as np

import torch


DataType = Union[np.ndarray, torch.Tensor]


def multi_hot_encode(sequences, num_classes: int, dtype=np.int64):
    result = np.zeros((len(sequences), num_classes), dtype=dtype)
    for i, seq in enumerate(sequences):
        result[i, seq] = 1
    return result


def scale_matrix(input_size: np.ndarray, output_size: np.ndarray):
    input_size = np.array(input_size)
    output_size = np.array(output_size)
    scale = output_size / input_size

    transform = np.eye(4)
    transform[:3, :3] = np.diag(scale)
    transform[:3, 3] += scale * 0.5 - 0.5

    return transform


def to_torch(x: np.ndarray):
    if min(x.strides) < 0:
        # pytorch doesn't like negative strides
        x = x.copy()
    x = torch.from_numpy(x)
    return x
