#!/bin/bash

# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

# usage: [RANDOM_SEED_START=...] [DATALOADER_SEED_START=...] [SEED_STEP=...] [FOLDS=...] [LABEL=...] [BUCKET=...] [WANDB_API_KEY=...] bin/ensemble/multitrain.sh <model> ...

set -e

[ $# -ge 1 ] || exit 1

model=$1
shift 1

LABEL=${LABEL:-$(hostname -s)}

random_seed_start=${RANDOM_SEED_START:-$(python -c "from rsna.${model} import conf; print(conf.RANDOM_SEED)")}
dataloader_seed_start=${DATALOADER_SEED_START:-$(python -c "from rsna.${model} import conf; print(conf.DATALOADER_SEED)")}
seed_step=${SEED_STEP:-$(python -c "from rsna.${model} import conf; print(round(1 / conf.VAL_SIZE))")}

i=0
while :; do
    random_seed=$((random_seed_start + i * seed_step))
    dataloader_seed=$((dataloader_seed_start + i * seed_step))

    FOLDS="$FOLDS" LABEL="${LABEL}_rs$random_seed" BUCKET="$BUCKET" bin/ensemble/train_"$model".sh "$@" -C RANDOM_SEED $random_seed -C DATALOADER_SEED $dataloader_seed

    i=$((i + 1))
done
