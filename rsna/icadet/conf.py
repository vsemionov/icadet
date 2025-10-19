# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

import torch.nn as nn

import cv2

from .excl import CORRUPTED_SERIES  # noqa (used elsewhere)


# general

DEBUG = False
VERBOSE = False

RANDOM_SEED = 0


# data

DATASET_VERSION = 4

DATA_FRAC = 1
DATA_FOLD = None
VAL_SIZE = 0.125
DATASET_SEED = 42
DATALOADER_SEED = 42

IMAGE_SIZE = 128
NUM_SLICES = 128

CROP_EXPANSION = 0  # intended to be 0.1, but reverted to reflect the released weights, trained without it due to a bug

IMAGE_INTERPOLATION = cv2.INTER_LINEAR
VOLUME_INTERPOLATION = 'trilinear'
VOLUME_PADDING = 'reflection'

ORIENTATION_EPS_DEG = 1
MAX_MISORIENTED = 1

RESCALE_VALUES = True
VALUE_CLIPPING = {
    'HU': [None],
    None: [None],
}
VALUE_MASKING = {
    'HU': [False],
    None: [False],
}
ZSCORE_NORMALIZER = {
    'HU': ('instance', None),
    None: ('instance', None),
}

XFLIP_PROB = 0.5
YFLIP_PROB = 0
ZFLIP_PROB = 0
XSCALE_RANGE = (0.9, 1.1)
YSCALE_RANGE = (0.9, 1.1)
ZSCALE_RANGE = (0.9, 1.1)
XROTATE_RANGE = (-10, 10)
YROTATE_RANGE = (-10, 10)
ZROTATE_RANGE = (-10, 10)
XTRANSLATE_RANGE = (-0.1, 0.1)
YTRANSLATE_RANGE = (-0.1, 0.1)
ZTRANSLATE_RANGE = (-0.1, 0.1)
BRIGHTNESS_RANGE = (0.8, 1.2)
CONTRAST_RANGE = (0.8, 1.2)
LOG_GAMMA_RANGE = (-0.2, 0.2)
BIAS_FIELD_FIRST = True
BIAS_FIELD_ORDER = 3
BIAS_FIELD_RANGE = (-0.3, 0.3)
NOISE_SIGMA = 0.05
SLICEWISE_TRANSFORM = True

CUDA_TRANSFORMS = False

BATCH_SIZE = 8
NUM_WORKERS = 4

H5_ZSTD_CLEVEL = None


# model

NUM_PLANES = 64
LAYER_SIZES = [2, 2, 2, 2]
NORM_CLASS = nn.InstanceNorm3d
ZERO_INIT_RESIDUAL = False
DROPOUT = 0

LOSS_ALPHA = 0.25
LOSS_GAMMA = 2

MASK_DIAGNOSIS = False
PREDICT_FULL_DIAGNOSIS = False

METRIC_BOOTSTRAPS = 0
METRIC_ALPHA = 0.05

LR = 0.5e-4
END_LR = LR
OPT_BETAS = (0.9, 0.999)
WEIGHT_DECAY = 3e-2


# training

DEVICES = 'auto'
STRATEGY = 'auto'
PRECISION = '16-mixed'
MAX_EPOCHS = 300
GRAD_ACCUM = 1
DETERMINISTIC = False  # conv3d is not deterministic

WARMUP_EPOCHS = 10
EMA_DECAY = 0.99975


# prediction

TTA_XFLIP = True
TTA_YFLIP = False
TTA_ZFLIP = False
TTA_BRIGHTNESS = 0
TTA_CONTRAST = 0
