#!/usr/bin/env python

# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

import sys
from pathlib import Path

import pandas as pd

import click

sys.path.append(str(Path(__file__).parent.parent))
from rsna.infer import ModelInference
from rsna.specs import ALL_CLASS_NAMES


@click.command()
@click.argument('series_paths', type=click.Path(exists=True, file_okay=False, path_type=Path), nargs=-1)
@click.option('--nc', '--num-cowloc-models', 'num_cowloc_models', type=int)
@click.option('--ni', '--num-icadet-models', 'num_icadet_models', type=int)
@click.option('--ctta/--no-ctta', '--cowloc-tta/--no-cowloc-tta', 'cowloc_tta', default=False)
@click.option('--itta/--no-itta', '--icadet-tta/--no-icadet-tta', 'icadet_tta', default=False)
@click.option('--mco', '--multicrop-offset', 'multicrop_offset', type=float, default=0)
@click.option('--mcr', '--multicrop-reduction', 'multicrop_reduction', type=click.Choice(['max', 'mean']),
    default='max')
def main(
        series_paths: tuple[Path, ...],
        num_cowloc_models: int,
        num_icadet_models: int,
        cowloc_tta: bool,
        icadet_tta: bool,
        multicrop_offset: float,
        multicrop_reduction: str,
):
    cowloc_checkpoint_dir = Path('models/cowloc')
    icadet_checkpoint_dir = Path('models/icadet')

    if num_cowloc_models is None:
        cowloc_checkpoint_paths = cowloc_checkpoint_dir / 'final.pt'
    else:
        cowloc_checkpoint_paths = [cowloc_checkpoint_dir / f'final-{i}.pt' for i in range(num_cowloc_models)]

    if num_icadet_models is None:
        icadet_checkpoint_paths = icadet_checkpoint_dir / 'best.pt'
    else:
        icadet_checkpoint_paths = [icadet_checkpoint_dir / f'best-{i}.pt' for i in range(num_icadet_models)]

    model_inference = ModelInference(
        cowloc_checkpoint_paths=cowloc_checkpoint_paths,
        icadet_checkpoint_paths=icadet_checkpoint_paths,
        cowloc_tta=cowloc_tta,
        icadet_tta=icadet_tta,
        multicrop_offset=multicrop_offset,
        multicrop_reduction=multicrop_reduction,
    )

    for i, series_path in enumerate(series_paths):
        print(f'{series_path}:')
        diagnosis = model_inference.infer(series_path)
        diagnosis = pd.Series(diagnosis, index=ALL_CLASS_NAMES)
        print(diagnosis.to_string())
        if i < len(series_paths) - 1:
            print()


if __name__ == "__main__":
    main()
