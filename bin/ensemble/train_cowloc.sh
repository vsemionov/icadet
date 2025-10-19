#!/bin/bash

# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

# usage: [FOLDS=...] [LABEL=...] [BUCKET=...] [WANDB_API_KEY=...] bin/ensemble/train_cowloc.sh ...

set -e

start_time=$(date -u +%Y%m%d-%H%M%S)

LABEL=${LABEL:-$(hostname -s)}

bin/train_cowloc.py --precache "$@"

FOLDS=${FOLDS:-$(seq 0 3)}
for FOLD in $FOLDS; do
    bin/train_cowloc.py "$@" -f "$FOLD" -n "$LABEL $* (fold $FOLD)"

    mv models/cowloc/final.ckpt models/cowloc/final-"$FOLD".ckpt
    mv models/cowloc/final.pt models/cowloc/final-"$FOLD".pt

    if [ -n "$BUCKET" ]; then
        aws s3 cp models/cowloc/final-"$FOLD".ckpt s3://"$BUCKET"/cowloc/"$LABEL"/"$start_time"/
        aws s3 cp models/cowloc/final-"$FOLD".pt s3://"$BUCKET"/cowloc/"$LABEL"/"$start_time"/
    fi
done
