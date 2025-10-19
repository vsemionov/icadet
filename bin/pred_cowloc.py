#!/usr/bin/env python

# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

import sys
from pathlib import Path
import multiprocessing as mp

import pandas as pd

import torch

import pytorch_lightning as pl

import click
from tqdm.auto import tqdm

sys.path.append(str(Path(__file__).parent.parent))
from rsna.cowloc.model import COWLocator
from rsna.cowloc.datamodule import COWLocatorDataModule
from rsna.cowloc import conf
from rsna.ensemble import ModelEnsemble


@click.command()
@click.option('-n', '--num-models', type=int)
def main(num_models: int):
    dataset_path = Path('data/rsna-intracranial-aneurysm-detection')
    checkpoint_dir = Path('models/cowloc')
    cache_path = Path('cache')
    output_path = Path('output')

    dev_mode = not torch.cuda.is_available()
    batch_size = 2 if dev_mode else conf.BATCH_SIZE

    mp.set_start_method('fork')

    pl.seed_everything(conf.RANDOM_SEED, workers=True)

    trainer = pl.Trainer(
        deterministic=conf.DETERMINISTIC,
        devices=conf.DEVICES,
    )

    models = []
    datamodules = []
    for i in range(num_models if num_models is not None else 1):
        filename = 'final.ckpt' if num_models is None else f'final-{i}.ckpt'
        checkpoint_path = checkpoint_dir / filename

        datamodule = COWLocatorDataModule.load_from_checkpoint(
            checkpoint_path,
            dataset_path=dataset_path,
            cache_read_path=cache_path,
            cache_write_path=cache_path,
            batch_size=batch_size,
        )
        datamodules.append(datamodule)

        model = COWLocator.load_from_checkpoint(checkpoint_path, map_location='cpu')
        models.append(model)

        if num_models is not None:
            print(f'Model {i}:')

        model.tta = True
        trainer.validate(model, datamodule=datamodule)

    datamodule = datamodules[0]
    model = models[0] if num_models is None else ModelEnsemble(models)

    preds = trainer.predict(model, datamodule=datamodule)
    preds = torch.cat(preds).tolist()

    datamodule.setup('raw')

    labeled = []
    dataset = datamodule.raw_dataset
    exclude_targets = (conf.CORRUPTED_SERIES | conf.CORRUPTED_MASKS) - conf.INCLUDE_TARGETS
    for i in tqdm(range(len(dataset)), desc=f'Loading labels'):
        series = dataset.series[i]
        if series in exclude_targets:
            continue
        _, bbox, _ = dataset[i]
        bbox = bbox.tolist()
        labeled.append([series, bbox])
    labeled = pd.DataFrame(labeled, columns=['SeriesInstanceUID', 'bbox'])

    unlabeled = []
    dataset = datamodule.predict_dataset
    for i in range(len(dataset)):
        series = dataset.series[i]
        bbox = preds[i]
        unlabeled.append([series, bbox])
    unlabeled = pd.DataFrame(unlabeled, columns=labeled.columns)

    labeled['source'] = 'targets'
    unlabeled['source'] = 'preds'
    cowlocs = pd.concat([labeled, unlabeled])
    cowlocs = cowlocs.sort_values('SeriesInstanceUID')
    csv_path = output_path / 'cowlocs.csv'
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    cowlocs.to_csv(csv_path, index=False)
    print(f'Saved output to: {csv_path}')

if __name__ == "__main__":
    main()
