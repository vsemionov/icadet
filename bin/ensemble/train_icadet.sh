#!/bin/bash

# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

# usage: [FOLDS=...] [LABEL=...] [BUCKET=...] [WANDB_API_KEY=...] bin/ensemble/train_icadet.sh ...

set -e

start_time=$(date -u +%Y%m%d-%H%M%S)

LABEL=${LABEL:-$(hostname -s)}

bin/train_icadet.py --precache "$@"

FOLDS=${FOLDS:-$(seq 0 7)}
for FOLD in $FOLDS; do
    bin/train_icadet.py "$@" -f "$FOLD" -n "$LABEL $* (fold $FOLD)"

    mv models/icadet/best.ckpt models/icadet/best-"$FOLD".ckpt
    mv models/icadet/final.ckpt models/icadet/final-"$FOLD".ckpt
    mv models/icadet/best.pt models/icadet/best-"$FOLD".pt
    mv models/icadet/final.pt models/icadet/final-"$FOLD".pt

    if [ -n "$BUCKET" ]; then
        aws s3 cp models/icadet/best-"$FOLD".pt s3://"$BUCKET"/icadet/"$LABEL"/"$start_time"/
        aws s3 cp models/icadet/final-"$FOLD".pt s3://"$BUCKET"/icadet/"$LABEL"/"$start_time"/
    fi
done
