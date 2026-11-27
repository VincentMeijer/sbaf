#!/usr/bin/env python
"""Apply MTG-FCI to GOES-ABI SBAFs and compare ash RGBs.

Loads the polynomial SBAFs in ``data/sbaf/mtg1_to_goes16_*.json``, which map
the MTG-FCI IR8.7, IR10.5, and IR12.3 brightness temperatures to proxies for
GOES-R ABI bands 11, 14, and 15. The example in ``__main__`` reads an FCI L1C
scene with satpy and renders the ash RGB with and without the adjustment.

Requires satpy for the example: uv run --with satpy python scripts/apply_sbaf_mtg_fci.py
"""

import glob
import os

import numpy as np

from sbaf import SBAF

SBAF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "data", "sbaf")
OUTPUT_BANDS = ["GOES16_CH11", "GOES16_CH14", "GOES16_CH15"]
DEGREE = 3
VARIANT_PREFIXES = {"iasi": "mtg1_to_goes16_iasi", "original": "mtg1_to_goes16"}


def load_mtg_to_goes_sbafs(sbaf_dir=SBAF_DIR, variant="iasi"):
    """Load the fitted MTG-FCI to GOES-ABI SBAFs.

    Parameters
    ----------
    sbaf_dir : str, default=data/sbaf
        Directory containing the SBAF JSON files.
    variant : {"iasi", "original"}, default="iasi"
        ``"iasi"`` loads the SBAFs refit from the IASI dataset, which are
        the correct choice for FCI brightness temperatures produced with
        the operational (PUG/satpy) radiance-to-BT conversion. ``"original"``
        loads the historical coefficients, which were trained on FCI BTs
        converted with a flawed formula and are only self-consistent with
        inputs converted the same way (see
        data/sbaf/mtg1_to_goes16_provenance.json).

    Returns
    -------
    sbafs : dict of str to SBAF
        Fitted SBAF per output band name.

    Raises
    ------
    ValueError
        If `variant` is not one of the supported values.
    """
    if variant not in VARIANT_PREFIXES:
        raise ValueError(
            f"Unknown SBAF variant {variant!r}; expected one of "
            f"{sorted(VARIANT_PREFIXES)}.")
    prefix = VARIANT_PREFIXES[variant]
    return {band: SBAF.load(os.path.join(
                sbaf_dir, f"{prefix}_{band}_d{DEGREE}.json"))
            for band in OUTPUT_BANDS}


def apply_sbafs(ir87, ir105, ir123, sbafs=None):
    """Map MTG-FCI brightness temperatures to GOES-R ABI proxies.

    NaN values in any input channel propagate to NaN in all outputs.

    Parameters
    ----------
    ir87 : np.ndarray
        FCI IR87 channel brightness temperature (8.7 microns), K
    ir105 : np.ndarray
        FCI IR105 channel brightness temperature (10.5 microns), K
    ir123 : np.ndarray
        FCI IR123 channel brightness temperature (12.3 microns), K
    sbafs : dict of str to SBAF, optional
        SBAFs per output band, as returned by ``load_mtg_to_goes_sbafs``.
        Loaded from ``data/sbaf/`` when omitted.

    Returns
    -------
    ch11 : np.ndarray
        MTG-FCI proxy for GOES-R ABI band 11 (8.4 microns), K
    ch14 : np.ndarray
        MTG-FCI proxy for GOES-R ABI band 14 (11.2 microns), K
    ch15 : np.ndarray
        MTG-FCI proxy for GOES-R ABI band 15 (12.3 microns), K
    """
    if sbafs is None:
        sbafs = load_mtg_to_goes_sbafs()

    shape = ir87.shape
    inp = np.column_stack((np.ravel(ir87), np.ravel(ir105), np.ravel(ir123)))

    return tuple(sbafs[band].predict(inp).reshape(shape)
                 for band in OUTPUT_BANDS)


def get_ash(ch11, ch14, ch15, clip=True):
    """
    Produces the ash RGB for GOES-R ABI imagery.

    Parameters
    ----------
    ch11 : np.array
        Band 11 of GOES ABI, centered at 8.4 microns
    ch14 : np.array
        Band 14 of GOES ABI, centered at 11.2 microns
    ch15 : np.array
        Band 15 of GOES ABI, centered at 12.3 microns
    clip : bool (optional)
        Whether to clip values to [0,1]

    Returns
    -------
    ash : np.ndarray
        Ash RGB
    """

    rmin, rmax = (-4, 2)
    gmin, gmax = (-4, 5)
    bmin, bmax = (243, 303)

    if clip:
        transform = lambda X, _min, _max: np.clip((X-_min)/(_max-_min), 0, 1)
    else:
        transform = lambda X, _min, _max: (X > _min)*(X < _max)\
                                        *(np.array(X)-_min)/(_max-_min)

    ash = np.dstack((transform(ch15-ch14, rmin, rmax),
                     transform(ch14-ch11, gmin, gmax),
                     transform(ch14, bmin, bmax)))
    return ash


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from satpy import Scene

    plt.rc("font", family="serif")

    # Load MTG-FCI scene and resample
    scn = Scene(glob.glob("data/fci/*BODY*.nc"), "fci_l1c_nc")
    scn.load(["ir_87", "ir_105", "ir_123"])
    ls = scn.resample("eurol", resampler='nearest', radius_of_influence=5000)

    # Apply SBAFs to MTG-FCI channels
    ch11, ch14, ch15 = apply_sbafs(ls["ir_87"].values,
                                   ls["ir_105"].values,
                                   ls["ir_123"].values)

    # Get ash RGB from MTG-FCI channels directly
    mtg_ash = get_ash(ls['ir_87'].values,
                      ls['ir_105'].values,
                      ls['ir_123'].values)

    # Get ash RGB from MTG-FCI channels using SBAFs
    sbaf_ash = get_ash(ch11, ch14, ch15)

    fig, axes = plt.subplots(dpi=300, ncols=2)

    slice_row = slice(500, 1500)
    slice_col = slice(750, 1500)
    axes[0].imshow(mtg_ash[slice_row, slice_col])
    axes[1].imshow(sbaf_ash[slice_row, slice_col])
    axes[0].set(title="Original")
    axes[1].set(title="Using SBAFs")

    for i in range(2):
        axes[i].set_xticks([])
        axes[i].set_yticks([])

    plt.savefig("sbaf_ash_comparison.png", dpi=300, bbox_inches="tight")
