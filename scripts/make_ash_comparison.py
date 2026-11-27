#!/usr/bin/env python
"""Render the ash RGB comparison: native FCI bands vs old vs new SBAFs.

Loads the MTG FCI L1C chunks listed in ``data/fci_files.txt`` (download
them with ``download_fci.py``), resamples to the ``eurol`` area, applies
both SBAF variants from ``data/sbaf/``, and renders a three-panel ash RGB
comparison.

Install dependencies: uv sync --extra ash
"""

import glob
import os

import click
import matplotlib.pyplot as plt
import numpy as np

from apply_sbaf_mtg_fci import apply_sbafs, get_ash, load_mtg_to_goes_sbafs

SLICE_ROW = slice(500, 1500)
SLICE_COL = slice(750, 1500)


@click.command()
@click.option('--fci-dir', type=click.Path(exists=True), required=True,
              help='Directory containing the FCI L1C .nc chunks '
                   '(see download_fci.py).')
@click.option('--output', type=click.Path(), default='sbaf_ash_comparison.png',
              help='Output PNG path.')
def main(fci_dir, output):
    """Render the three-panel ash RGB comparison figure."""
    from satpy import Scene

    plt.rc("font", family="serif")

    files = sorted(glob.glob(os.path.join(fci_dir, "*BODY*.nc")))
    if not files:
        raise click.ClickException(f"No FCI *BODY*.nc files found in {fci_dir}")
    print(f"{len(files)} FCI chunks")
    scn = Scene(files, "fci_l1c_nc")
    scn.load(["ir_87", "ir_105", "ir_123"])
    ls = scn.resample("eurol", resampler="nearest", radius_of_influence=5000)

    ir87 = ls["ir_87"].values
    ir105 = ls["ir_105"].values
    ir123 = ls["ir_123"].values

    old = apply_sbafs(ir87, ir105, ir123,
                      sbafs=load_mtg_to_goes_sbafs(variant="original"))
    new = apply_sbafs(ir87, ir105, ir123,
                      sbafs=load_mtg_to_goes_sbafs(variant="iasi"))

    panels = [
        ("FCI bands (no SBAF)", get_ash(ir87, ir105, ir123)),
        ("Old SBAFs", get_ash(*old)),
        ("New SBAFs (IASI refit)", get_ash(*new)),
    ]

    fig, axes = plt.subplots(dpi=300, ncols=3, figsize=(12, 5.5))
    for ax, (title, ash) in zip(axes, panels):
        ax.imshow(ash[SLICE_ROW, SLICE_COL])
        ax.set(title=title)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.savefig(output, dpi=300, bbox_inches="tight")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
