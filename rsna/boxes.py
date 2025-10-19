# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

import numpy as np

import torch

from .utils import DataType


def compute_bbox(mask: np.ndarray):
    # ----xxxx----
    bbox = np.empty((3, 2))  # (xyz) x (center, size)

    binmask = mask > 0

    for axis in range(3):
        proj = binmask.any(axis=tuple(i for i in range(3) if i != axis))
        s = proj.shape[0]
        v1 = proj.argmax()
        v2 = s - proj[::-1].argmax()

        v = (v1 + v2) / (2 * s)
        w = (v2 - v1) / s
        bbox[2 - axis] = v, w

    return bbox


def _copy_data(data: DataType):
    return data.copy() if isinstance(data, np.ndarray) else data.clone()


def cw2xw(bbox: DataType):
    bbox = _copy_data(bbox)
    bbox[..., 0] -= bbox[..., 1] / 2
    return bbox


def xw2cw(bbox: DataType):
    bbox = _copy_data(bbox)
    bbox[..., 0] += bbox[..., 1] / 2
    return bbox


def xw2xx(bbox: DataType):
    bbox = _copy_data(bbox)
    bbox[..., 1] += bbox[..., 0]
    return bbox


def xx2xw(bbox: DataType):
    bbox = _copy_data(bbox)
    bbox[..., 1] -= bbox[..., 0]
    return bbox


def contains(bbox: DataType, point: DataType):
    bbox = xw2xx(cw2xw(bbox))
    return ((point >= bbox[..., 0]) & (point <= bbox[..., 1])).all(-1)


def iou3d(boxes1: DataType, boxes2: DataType, matrix: bool = False):
    if isinstance(boxes1, np.ndarray):
        lib = np
        split = np.split
        zero = 0
    else:
        lib = torch
        split = torch.chunk
        zero = torch.tensor(0, device=boxes1.device)
    T = lambda x: x if x.ndim < 2 else x.T  # prevents a pytorch warning when transposing 1d tensors

    boxes1 = xw2xx(cw2xw(boxes1)).reshape(-1, 6)
    boxes2 = xw2xx(cw2xw(boxes2)).reshape(-1, 6)

    x11, x12, y11, y12, z11, z12 = split(boxes1, 6, 1) if matrix else boxes1.T  # split() keeps dims
    x21, x22, y21, y22, z21, z22 = split(boxes2, 6, 1) if matrix else boxes2.T

    x1 = lib.maximum(x11, T(x21))
    x2 = lib.minimum(x12, T(x22))
    y1 = lib.maximum(y11, T(y21))
    y2 = lib.minimum(y12, T(y22))
    z1 = lib.maximum(z11, T(z21))
    z2 = lib.minimum(z12, T(z22))

    intersection = lib.maximum(x2 - x1, zero) * lib.maximum(y2 - y1, zero) * lib.maximum(z2 - z1, zero)
    area1 = (x12 - x11) * (y12 - y11) * (z12 - z11)
    area2 = (x22 - x21) * (y22 - y21) * (z22 - z21)
    iou = intersection / (area1 + T(area2) - intersection)
    return iou
