#!/bin/bash

# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

# usage: [FOLDS=...] [LABEL=...] [BUCKET=...] [WANDB_API_KEY=...] bin/release/cowloc.sh

set -e

FOLDS="$FOLDS" LABEL="$LABEL" BUCKET="$BUCKET" bin/ensemble/train_cowloc.sh -j 8 -e 57600 -w 1600 --ema 0.9999375
bin/crossval.py cowloc -n 4 >cv.cowloc.v16-cand.out 2>&1
bin/pred_cowloc.py -n 4
cp output/cowlocs.csv output/cowlocs.v8-cand.csv
bin/train_icadet.py --precache >precache.v8-cand.out 2>&1
