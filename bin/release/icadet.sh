#!/bin/bash

# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

# usage: [FOLDS=...] [LABEL=...] [BUCKET=...] [WANDB_API_KEY=...] bin/release/icadet.sh

set -e

FOLDS="$FOLDS" LABEL="$LABEL" BUCKET="$BUCKET" bin/ensemble/train_icadet.sh
bin/crossval.py icadet -n 8 >cv.icadet.v12-cand.out 2>&1
