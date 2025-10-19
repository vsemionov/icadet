# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

import torch.nn as nn

import cv2

from .excl import CORRUPTED_SERIES, CORRUPTED_MASKS, TRANSPOSED_MASKS, INCLUDE_TARGETS  # noqa (used elsewhere)


# general

DEBUG = False
VERBOSE = False

RANDOM_SEED = 0


# data

DATASET_VERSION = 4

DATA_FOLD = None
VAL_SIZE = 0.25
DATASET_SEED = 42
DATALOADER_SEED = 42

IMAGE_SIZE = 256
NUM_SLICES = IMAGE_SIZE  # must be equal

IMAGE_INTERPOLATION = cv2.INTER_LINEAR
VOLUME_INTERPOLATION = 'trilinear'
BORDER_MODE = cv2.BORDER_REFLECT

ORIENTATION_EPS_DEG = 1
MAX_MISORIENTED = 1

SEG_MAJOR_EPS = 25
SEG_MAJOR_N = 5

RESCALE_VALUES = True
VALUE_CLIPPING_VOL = {
    'HU': [None],
    None: [None],
}
VALUE_CLIPPING_PROJ = {
    'HU': [('pct', [1, 99])] * 3,
    None: [('pct', [1, 99])] * 3,
}
VALUE_MASKING = {
    'HU': [False],
    None: [False],
}
PROJ_CHANNELS = {
    'HU': [0, 0, 0],
    None: [0, 0, 0],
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
XTRANSLATE_RANGE = (-0.1, 0.1)
YTRANSLATE_RANGE = (-0.1, 0.1)
ZTRANSLATE_RANGE = (-0.1, 0.1)
BRIGHTNESS_RANGE = (0.8, 1.2)
CONTRAST_RANGE = (0.8, 1.2)
LOG_GAMMA_RANGE = (-0.2, 0.2)
BIAS_FIELD_FIRST = False
BIAS_FIELD_ORDER = 3
BIAS_FIELD_RANGE = (-0.3, 0.3)
BLUR_SIGMA = 0
NOISE_SIGMA = 0.05
GROUPWISE_TRANSFORM = False

BATCH_SIZE = 16
NUM_WORKERS = 4


# model

PLANES_PER_GROUP = 32
LAYER_SIZES = [2, 2, 2, 2]
NORM_CLASS = nn.InstanceNorm2d
ZERO_INIT_RESIDUAL = False
DROPOUT = 0

LOSS_DELTA = 0.1

LR = 3e-4
END_LR = 0
OPT_BETAS = (0.9, 0.999)
WEIGHT_DECAY = 0


# training

DEVICES = 'auto'
STRATEGY = 'auto'
PRECISION = '32-true'
MAX_EPOCHS = 14400
GRAD_ACCUM = 1
DETERMINISTIC = True

WARMUP_EPOCHS = 400
EMA_DECAY = 0.99975


# prediction

TTA_XFLIP = True
TTA_YFLIP = False
TTA_ZFLIP = False
TTA_BRIGHTNESS = 0
TTA_CONTRAST = 0
