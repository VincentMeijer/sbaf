#!/usr/bin/env python
# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "sbaf",
#     "click",
#     "iasi-nat-reader",
#     # The published IASI dataset was built with these versions. The SRF
#     # convolution (scipy.integrate.simpson) differs in the last bits of
#     # float64 between scipy releases, so these pins are what make the
#     # Parquet values, and hence the fitted SBAFs, reproduce bit-for-bit.
#     "numpy==1.26.4",
#     "scipy==1.12.0",
#     "pandas==2.2.0",
#     "pyarrow==15.0.0",
# ]
#
# [tool.uv.sources]
# sbaf = { path = "..", editable = true }
# iasi-nat-reader = { git = "https://github.com/ronnychou/iasi_nat_reader", rev = "7b398945fa1d74a4d83e343d697daa7bf2f9ef4c" }
# ///
"""Create IASI datasets for SBAF computation.

Processes IASI L1C native files by convolving hyperspectral radiances
with Spectral Response Functions (SRFs) from multiple satellite sensors.
Outputs Parquet files with per-pixel brightness temperatures and metadata.

Run with ``uv run scripts/create_iasi_dataset.py``: uv then builds the
pinned environment declared in the inline metadata above (locked in
``create_iasi_dataset.py.lock``), which reproduces the published dataset
exactly. With the ``dataset`` extra and current NumPy/SciPy instead,
band radiances agree to ~1e-14 relative but not bit-for-bit.
"""

import glob
import os
import datetime as dt
from collections import defaultdict

import numpy as np
import pandas as pd
import click


def _fromstring_compat(string, dtype=float, count=-1, *, sep="", **kwargs):
    """Stand-in for ``numpy.fromstring`` supporting binary mode.

    iasi_nat_reader decodes records with ``numpy.fromstring(raw, dtype)``.
    That binary mode was removed in NumPy 2.3. ``frombuffer`` followed by
    a copy returns the same writable array the old call did.
    """
    if sep == "":
        return np.frombuffer(string, dtype=dtype, count=count, **kwargs).copy()
    return _numpy_fromstring(string, dtype=dtype, count=count, sep=sep, **kwargs)


# Must be patched before iasi_nat_reader is imported: its modules bind
# ``from numpy import fromstring`` at import time
_numpy_fromstring = np.fromstring
np.fromstring = _fromstring_compat

from iasi_nat_reader import L1cNativeFile  # noqa: E402
from iasi_nat_reader.generic import read as _iasi_read  # noqa: E402


def _read_vint_compat(raw_data, dtype):
    """NumPy 2 compatible ``iasi_nat_reader.generic.read.read_vint``.

    Decodes EPS variable-scale integers (1 scale byte + big-endian
    mantissa). The original multiplies uint8 columns by Python ints up to
    2**24, which relied on NumPy 1.x value-based casting to promote to
    uint32; NumPy 2 (NEP 50) raises OverflowError instead. Casting to
    uint32 first gives the same integers.
    """
    itsz = int(dtype[-1])
    dtype = dtype.replace("v", "")
    n_elements = len(raw_data) // (itsz + 1)
    as_uint_data = np.frombuffer(raw_data, dtype=">u1").reshape(n_elements, itsz + 1)
    mantissa = np.zeros((n_elements,), dtype=">u4")
    for i in range(1, itsz + 1):
        mantissa += as_uint_data[:, i].astype(np.uint32) * np.uint32(2 ** (8 * (itsz - i)))
    return mantissa.astype(dtype) / 10.0 ** np.int8(as_uint_data[:, 0])


_iasi_read.read_vint = _read_vint_compat

from sbaf.registry import get_data_dir
from sbaf.srf import SpectralResponseFunction

# Each IASI scan line contains 30 measurement positions, with 4 pixels each
N_IASI_MEASURE_POS = 30
N_IASI_PIXELS = 4

# Reference time used within IASI records
IASI_REF_TIME = dt.datetime(2000, 1, 1)


def get_time_from_mdr(mdr):
    """Extract UTC timestamps from an IASI measurement data record.

    Parameters
    ----------
    mdr : object
        IASI measurement data record from L1cNativeFile.

    Returns
    -------
    times : ndarray
        Array of datetime objects, duplicated across 4 pixels per position.
    """
    raw_times = mdr.ONBoardUTC

    times = [IASI_REF_TIME + dt.timedelta(days=int(days)) \
             + dt.timedelta(seconds=millisecs / 1000.0) for (days, millisecs) in zip(*raw_times.T)]

    # Duplicate time across 4 pixels at each measurement position
    return np.array([[times[i]] * N_IASI_PIXELS for i in range(len(times))])


def get_geodetic_from_mdr(mdr):
    """Extract longitude and latitude from an IASI measurement data record.

    Parameters
    ----------
    mdr : object
        IASI measurement data record.

    Returns
    -------
    longitude : ndarray
        Longitude values.
    latitude : ndarray
        Latitude values.
    """
    coords = mdr.GGeoSondLoc
    latitude = coords[:,:,1]
    longitude = coords[:,:,0]
    return longitude, latitude


def get_cloud_cover_from_mdr(mdr):
    """Extract AVHRR cloud fraction from an IASI measurement data record.

    Parameters
    ----------
    mdr : object
        IASI measurement data record.

    Returns
    -------
    cloud_fraction : ndarray
        Cloud fraction values from co-located AVHRR observations.
    """
    return mdr.GEUMAvhrr1BCldFrac


def get_land_fraction_from_mdr(mdr):
    """Extract AVHRR land fraction from an IASI measurement data record.

    Parameters
    ----------
    mdr : object
        IASI measurement data record.

    Returns
    -------
    land_fraction : ndarray
        Land fraction values from co-located AVHRR observations.
    """
    return mdr.GEUMAvhrr1BLandFrac


def process_iasi_file(filename, srf_filenames, srf_names, srfs,
                      save_path=None, iasi_row_spacing=1):
    """Process a single IASI L1C file into a Parquet dataset.

    Parameters
    ----------
    filename : str
        Path to the IASI L1C native file.
    srf_filenames : list of str
        SRF filenames (basenames) to apply.
    srf_names : list of str
        Column names for each SRF output.
    srfs : dict
        Mapping of SRF filename to SpectralResponseFunction instance.
    save_path : str, optional
        Output Parquet file path. Defaults to current directory.
    iasi_row_spacing : int, default=1
        Process every N-th scan line (1 = all lines).
    """
    l1c_file = L1cNativeFile(filename, None)
    wavenumbers = l1c_file.get_channels()

    results = defaultdict(list)
    n_mdrs = len(l1c_file.mdrs)
    for idx in range(0, n_mdrs, iasi_row_spacing):

        mdr = l1c_file.mdrs[idx]
        results["time"].extend(get_time_from_mdr(mdr).flatten())

        lons, lats = get_geodetic_from_mdr(mdr)
        results["longitude"].extend(lons.flatten())
        results["latitude"].extend(lats.flatten())

        results["IASI_pixel"].extend(list(range(1, 5)) * N_IASI_MEASURE_POS)
        results["IASI_row"].extend([idx] * N_IASI_MEASURE_POS * N_IASI_PIXELS)

        results["AHVRR_cloud_fraction"].extend(get_cloud_cover_from_mdr(mdr).flatten())
        results["AVHRR_land_fraction"].extend(get_land_fraction_from_mdr(mdr).flatten())

        rads = mdr.GS1cSpect
        rad = rads[:, :, :].reshape(-1, len(wavenumbers))

        for fn, name in zip(srf_filenames, srf_names):
            results[name].extend(srfs[fn].get_response(rad, wavenumbers=wavenumbers))

    df = pd.DataFrame(results)
    if save_path is None:
        save_path = "./" + os.path.basename(filename).replace(".nat", ".parquet")
    df.to_parquet(save_path)


@click.command()
@click.option('--srf-dir', type=click.Path(exists=True),
              default=get_data_dir,
              help='Directory containing SRF files organized in subdirectories. '
                   'Defaults to the sbaf registry cache; populate it with '
                   'sbaf.download(<sensor>).')
@click.option('--iasi-dir', type=click.Path(exists=True),
              required=True,
              help='Directory containing IASI L1C .nat files (searched recursively).')
@click.option('--output-dir', type=click.Path(),
              default='./data/iasi/',
              help='Directory to save output Parquet files.')
@click.option('--row-spacing', type=int, default=1,
              help='Process every N-th IASI scan line (1 = all lines).')
def main(srf_dir, iasi_dir, output_dir, row_spacing):
    """Process IASI L1C files into Parquet datasets using SRFs."""
    os.makedirs(output_dir, exist_ok=True)

    # Load all SRFs
    srf_files = glob.glob(os.path.join(srf_dir, "*/*.txt"))
    srfs = {}
    for file in srf_files:
        srfs[os.path.basename(file)] = SpectralResponseFunction(file)

    srf_filenames = [f'GOES-R_ABI_PFM_SRF_CWG_ch{str(i)}.txt' for i in range(8, 17)] \
                + [f'rtcoef_himawari_9_ahi_srf_ch{str(i).rjust(2, "0")}.txt' for i in range(7, 17)]\
                + [f'rtcoef_msg_4_seviri_srf_ch{str(i).rjust(2, "0")}.txt' for i in range(5, 12)]\
                + [f'rtcoef_mtg_1_fci_srf_ch{str(i).rjust(2, "0")}.txt' for i in range(10, 17)]

    srf_names = [f"GOES16_CH{str(i).rjust(2,'0')}" for i in range(8, 17)] \
                + [f"HIMAWARI9_CH{str(i).rjust(2,'0')}" for i in range(7, 17)]\
                + [f"MSG4_CH{str(i).rjust(2,'0')}" for i in range(5, 12)]\
                + [f"MTG1_CH{str(i).rjust(2,'0')}" for i in range(10, 17)]

    paths = np.sort(glob.glob(os.path.join(iasi_dir, "**/*.nat"), recursive=True))

    for p in paths:
        save_path = os.path.join(output_dir, os.path.basename(p).replace(".nat", ".parquet"))
        if os.path.exists(save_path):
            print(f"Already found {save_path}")
        else:
            print(f"Started processing {save_path}")
            process_iasi_file(p, srf_filenames, srf_names, srfs,
                              save_path=save_path, iasi_row_spacing=row_spacing)
            print(f"Finished processing {save_path}")


if __name__ == "__main__":
    main()
