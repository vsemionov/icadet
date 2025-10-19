#!/usr/bin/env python

# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

import os
import sys
from pathlib import Path
from ast import literal_eval
import shutil
import multiprocessing as mp

import torch

import pytorch_lightning as pl
from pytorch_lightning.loggers import CSVLogger, WandbLogger
from pytorch_lightning.callbacks import ModelSummary, ModelCheckpoint, LearningRateMonitor, TQDMProgressBar

import wandb
import click
from tqdm.auto import tqdm

sys.path.append(str(Path(__file__).parent.parent))
from rsna.icadet import conf
from rsna.training import ModelEMA
from rsna.data import compute_stats


@click.command()
@click.option('-C', '--config', nargs=2, multiple=True)
@click.option('-c', '--checkpoint', type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option('-e', '--epochs', type=int)
@click.option('-w', '--warmup', type=int, default=conf.WARMUP_EPOCHS)
@click.option('--ema', type=float, default=conf.EMA_DECAY)
@click.option('--train/--no-train', default=True)
@click.option('--log/--no-log', default=True)
@click.option('-p', '--project', default='RSNA ICA Detector')
@click.option('-n', '--name')
@click.option('--tta/--no-tta', default=False)
@click.option('--precache', is_flag=True)
@click.option('--memcache', is_flag=True)
@click.option('--preload', is_flag=True)
@click.option('--stats', is_flag=True)
@click.option('-f', '--fold', type=int, default=conf.DATA_FOLD)
@click.option('-j', '--workers', type=int, default=conf.NUM_WORKERS)
@click.option('--cpu', is_flag=True)
def main(
        config: tuple,
        checkpoint: Path,
        epochs: int,
        warmup: int,
        ema: float,
        train: bool,
        log: bool,
        project: str,
        name: str,
        tta: bool,
        precache: bool,
        memcache: bool,
        preload: bool,
        stats: bool,
        fold: int,
        workers: int,
        cpu: bool,
):
    if config and len(set(list(zip(*config))[0])) != len(config):
        raise ValueError('Config option(s) specified more than once')
    for k, v in config:
        if not hasattr(conf, k):
            raise ValueError(f'{k}: invalid option')
        setattr(conf, k, literal_eval(v))

    if fold is not None:
        conf.RANDOM_SEED += fold
        conf.DATALOADER_SEED += fold

    from rsna.icadet.model import ICADetector
    from rsna.icadet.datamodule import ICADetectorDataModule

    dataset_path = Path('data') / 'rsna-intracranial-aneurysm-detection'
    checkpoint_dst_path = Path('models/icadet/best.ckpt')
    final_checkpoint_dst_path = Path('models/icadet/final.ckpt')
    cache_path = Path('cache')
    input_path = Path('output')
    output_path = Path('.')

    wandb_project = project
    wandb_run_name = name

    dev_mode = not cpu and not torch.cuda.is_available()

    if cpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

    pl.seed_everything(conf.RANDOM_SEED, workers=True)

    datamodule = ICADetectorDataModule(
        dataset_path=dataset_path,
        cache_read_path=cache_path,
        cache_write_path=cache_path,
        input_path=input_path,
        mem_caching=memcache,
        preload=preload,
        data_fold=fold,
        cuda_transforms=True,
        num_workers=workers,
    )

    if precache:
        _precache(datamodule)
        return

    if stats:
        _compute_stats(datamodule)
        return

    if preload:
        datamodule.setup('fit')

    model = ICADetector(
        num_planes=(4 if dev_mode else conf.NUM_PLANES),
        layer_sizes=([1, 1] if dev_mode else conf.LAYER_SIZES),
        class_probs=datamodule.train_class_probs,
        max_epochs=(epochs if epochs else conf.MAX_EPOCHS),
        warmup_epochs=warmup,
    )

    mp.set_start_method('forkserver')  # required to use CUDA in dataset

    logger = CSVLogger(output_path, name='icadet_logs') if train else False
    wandb_logger = WandbLogger(name=wandb_run_name, project=wandb_project)
    loggers = [logger, wandb_logger] if log and not dev_mode else logger

    model_summary = ModelSummary(max_depth=2)
    model_ema = [ModelEMA(decay=ema, warmup_epochs=warmup)] if ema else []
    model_checkpoint = ModelCheckpoint(
        monitor='val_auroc',
        mode='max',
        save_last='link',
        save_top_k=10,
    )
    lr_monitor = LearningRateMonitor()
    progress_bar = TQDMProgressBar(leave=False)
    callbacks = [model_summary, *model_ema, model_checkpoint, lr_monitor, progress_bar]

    trainer = pl.Trainer(
        limit_train_batches=(2 if dev_mode else None),
        limit_val_batches=(2 if dev_mode else None),
        max_epochs=(epochs if epochs else 2 if dev_mode else conf.MAX_EPOCHS),
        logger=loggers,
        callbacks=callbacks,
        devices=conf.DEVICES,
        strategy=conf.STRATEGY,
        precision=conf.PRECISION,
        deterministic=conf.DETERMINISTIC,
        accumulate_grad_batches=conf.GRAD_ACCUM,
        enable_model_summary=False,  # prevents a warning
        log_every_n_steps=min(len(datamodule.train_data) // datamodule.batch_size, 2 if dev_mode else 50),
    )

    if train:
        trainer.fit(model, datamodule=datamodule, ckpt_path=checkpoint)

        log_dir = Path(logger.save_dir) / logger.name / f'version_{logger.version}'
        checkpoint_path = log_dir / 'best.ckpt'
        if trainer.is_global_zero:
            shutil.copyfile(model_checkpoint.best_model_path, checkpoint_path)
            print(f'Saved best checkpoint to: {checkpoint_path}')

        final_checkpoint_path = log_dir / 'final.ckpt'
        trainer.save_checkpoint(final_checkpoint_path)
        if trainer.is_global_zero:
            print(f'Saved final checkpoint to: {final_checkpoint_path}')

            # export weights for use in inference
            weights_path = checkpoint_path.with_suffix('.pt')
            saved_model = ICADetector.load_from_checkpoint(checkpoint_path, map_location='cpu')
            state_dict = saved_model.model.state_dict()
            torch.save(state_dict, weights_path)
            print(f'Saved best weights to: {weights_path}')

            final_weights_path = final_checkpoint_path.with_suffix('.pt')
            saved_model = ICADetector.load_from_checkpoint(final_checkpoint_path, map_location='cpu')
            state_dict = saved_model.model.state_dict()
            torch.save(state_dict, final_weights_path)
            print(f'Saved final weights to: {final_weights_path}')

            checkpoint_dst_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(checkpoint_path, checkpoint_dst_path)
            shutil.copyfile(weights_path, checkpoint_dst_path.parent / weights_path.name)

            final_checkpoint_dst_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(final_checkpoint_path, final_checkpoint_dst_path)
            shutil.copyfile(final_weights_path, final_checkpoint_dst_path.parent / final_weights_path.name)

        checkpoint = checkpoint_path

        wandb.finish()

    trainer.logger = logger  # prevent logging during evaluation

    trainer.validate(model, datamodule=datamodule, ckpt_path=checkpoint)

    if tta:
        if trainer.is_global_zero:
            print('TTA:')
        model.tta = True
        trainer.validate(model, datamodule=datamodule)

    os._exit(0)  # hangs without this in spawn/forkserver mode


def _precache(datamodule):
    mp.set_start_method('fork')
    datamodule.setup('raw')

    dataset = datamodule.raw_dataset
    datamodule.raw_dataset.zscore_normalizer = {k: None for k in dataset.zscore_normalizer}  # reduce compute

    for _ in tqdm(datamodule.raw_dataloader(), desc='Precaching'):
        pass


def _compute_stats(datamodule):
    mp.set_start_method('fork')
    datamodule.setup('fit')

    dataset = datamodule.train_dataset
    dataset.zscore_normalizer = {k: None for k in dataset.zscore_normalizer}
    dataset.affine_sampler = None
    dataset.intensity_transform = None
    dataset.cuda_transforms = False
    dataset.with_rescale_type = True

    compute_stats(datamodule.train_dataloader(), dump=True)


if __name__ == "__main__":
    main()
