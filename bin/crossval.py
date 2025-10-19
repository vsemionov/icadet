#!/usr/bin/env python

# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

import os
import sys
from pathlib import Path
import multiprocessing as mp

import pandas as pd

import torch

import pytorch_lightning as pl

import click

sys.path.append(str(Path(__file__).parent.parent))
from rsna.cowloc.model import COWLocator
from rsna.cowloc.datamodule import COWLocatorDataModule
from rsna.cowloc import conf as cowloc_conf
from rsna.icadet.model import ICADetector
from rsna.icadet.datamodule import ICADetectorDataModule
from rsna.icadet import conf as icadet_conf


@click.command()
@click.argument('model_name', type=click.Choice(['cowloc', 'icadet']))
@click.option('-n', '--num-models', type=click.IntRange(min=1), required=True)
def main(model_name: str, num_models: int):
    if model_name == 'cowloc':
        model_class = COWLocator
        data_class = COWLocatorDataModule
        conf = cowloc_conf
        start_method = 'fork'
        ckpt_stem = 'final'

    elif model_name == 'icadet':
        model_class = ICADetector
        data_class = ICADetectorDataModule
        conf = icadet_conf
        start_method = 'forkserver'
        ckpt_stem = 'best'

    else:
        assert False

    dataset_path = Path('data/rsna-intracranial-aneurysm-detection')
    checkpoint_dir = Path(f'models/{model_name}')
    cache_path = Path('cache')
    input_path = Path('output')

    mp.set_start_method(start_method)

    pl.seed_everything(conf.RANDOM_SEED, workers=True)

    trainer = pl.Trainer(
        deterministic=conf.DETERMINISTIC,
        devices=conf.DEVICES,
    )

    scores = []
    tta_scores = []
    for i in range(num_models):
        checkpoint_path = checkpoint_dir / f'{ckpt_stem}-{i}.ckpt'

        try:
            datamodule = data_class.load_from_checkpoint(
                checkpoint_path,
                dataset_path=dataset_path,
                cache_read_path=cache_path,
                cache_write_path=cache_path,
            )
            model = model_class.load_from_checkpoint(checkpoint_path, map_location='cpu')

        except FileNotFoundError:
            datamodule = data_class(
                dataset_path=dataset_path,
                cache_read_path=cache_path,
                cache_write_path=cache_path,
                data_fold=i,
                **{
                    COWLocatorDataModule: dict(),
                    ICADetectorDataModule: dict(
                        input_path=input_path,
                        cuda_transforms=True,
                    ),
                }[data_class],
            )
            model = model_class(
                **(dict(class_probs=datamodule.train_class_probs) if model_class is ICADetector else {}),
            )
            weights_path = checkpoint_path.with_suffix('.pt')
            state_dict = torch.load(weights_path)
            model.model.load_state_dict(state_dict)
            print('Warning: only weights loaded, configuration may be incorrect')

        print(f'Model {i}:')

        results = trainer.validate(model, datamodule=datamodule)
        scores.append(results[0])

        print(f'Model {i} TTA:')

        model.tta = True
        results = trainer.validate(model, datamodule=datamodule)
        tta_scores.append(results[0])

    scores = pd.DataFrame(scores)
    print()
    print('Mean:')
    print(scores.mean(axis=0).to_string())
    print()
    print('Std:')
    print(scores.std(axis=0, ddof=0).to_string())

    tta_scores = pd.DataFrame(tta_scores)
    print()
    print('Mean TTA:')
    print(tta_scores.mean(axis=0).to_string())
    print()
    print('Std TTA:')
    print(tta_scores.std(axis=0, ddof=0).to_string())

    if start_method != 'fork':
        os._exit(0)


if __name__ == "__main__":
    main()
