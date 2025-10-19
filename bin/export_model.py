#!/usr/bin/env python

# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

from pathlib import Path

import torch

import click


@click.command()
@click.argument('checkpoint_path', type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option('-o', '--output', 'output_path', type=click.Path(dir_okay=False, path_type=Path))
def main(checkpoint_path: Path, output_path: Path | None):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state_dict = checkpoint['state_dict']
    prefix = 'model.'
    state_dict = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
    output_path = output_path or checkpoint_path.parent / f'{checkpoint_path.stem}-model.pt'
    torch.save(state_dict, output_path)


if __name__ == "__main__":
    main()
