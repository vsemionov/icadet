#!/bin/bash

# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

# usage: [FOLDS=...] [LABEL=...] [BUCKET=...] [WANDB_API_KEY=...] bin/hpsearch.sh

set -e

bin/train_icadet.py -C BIAS_FIELD_FIRST True -C LOG_GAMMA_RANGE "(-0.3, 0.3)" -C BIAS_FIELD_RANGE "(-0.3, 0.3)" -e 200 --project "RSNA ICADet Experiments" --name "bias_first log_gamma=0.3 bias_field=0.3"
bin/train_icadet.py -C BIAS_FIELD_FIRST True -C LOG_GAMMA_RANGE "(-0.4, 0.4)" -C BIAS_FIELD_RANGE "(-0.4, 0.4)" -e 200 --project "RSNA ICADet Experiments" --name "bias_first log_gamma=0.4 bias_field=0.4"

bin/train_icadet.py -C BIAS_FIELD_FIRST True -C BATCH_SIZE 32 -C LR "2e-4" -C LOG_GAMMA_RANGE "(-0.2, 0.2)" -C BIAS_FIELD_RANGE "(-0.2, 0.2)" -e 200 --project "RSNA ICADet Experiments" --name "bs=32 lr=2e-4 bias_first log_gamma=0.2 bias_field=0.2"
bin/train_icadet.py -C BIAS_FIELD_FIRST True -C BATCH_SIZE 8 -C LR "0.5e-4" -C LOG_GAMMA_RANGE "(-0.2, 0.2)" -C BIAS_FIELD_RANGE "(-0.2, 0.2)" -e 200 --project "RSNA ICADet Experiments" --name "bs=8 lr=0.5e-4 bias_first log_gamma=0.2 bias_field=0.2"
