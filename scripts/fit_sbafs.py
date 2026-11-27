#!/usr/bin/env python
"""Fit polynomial SBAFs from the processed IASI dataset.

Reproduces the published SBAFs from the Parquet dataset created by
``create_iasi_dataset.py`` from the IASI granules listed in
``data/iasi_products.txt``. The pipeline is fully deterministic:

1. Read all Parquet files in sorted filename order.
2. Convert band radiances to brightness temperature (Planck).
3. Drop rows with missing values.
4. Subsample every N-th pixel (default 500) to limit spatial
   auto-correlation between neighbouring IASI pixels.
5. Split 80/20 into train/test with a fixed seed (42).
6. Fit one polynomial SBAF per output channel with sbaf.SBAF.
7. Save each fitted SBAF as JSON plus a metrics/provenance file.

Run with: uv run python scripts/fit_sbafs.py --iasi-dir <parquet dir>
"""

import glob
import json
import os

import click
import numpy as np
import pandas as pd

from sbaf import SBAF, __version__
from sbaf import abi, fci, seviri

# Conversion functions from radiance to brightness temperature, keyed by
# the sensor prefix used in the dataset column names
RADIANCE2BT = {
    "MSG4": seviri.radiance2BT,
    "GOES16": abi.radiance2BT,
    "MTG1": fci.radiance2BT,
}

# Each entry defines one family of SBAFs: all input channels are used
# jointly to predict each output channel. Channel selections follow the
# ash-RGB bands used for GOES-16 ABI / MSG4 SEVIRI cross-calibration.
FITS = [
    {
        "name": "msg4_to_goes16",
        "inputs": ["MSG4_CH07", "MSG4_CH09", "MSG4_CH10"],
        "outputs": ["GOES16_CH11", "GOES16_CH13", "GOES16_CH14", "GOES16_CH15"],
        "degree": 5,
    },
    {
        "name": "goes16_to_msg4",
        "inputs": ["GOES16_CH11", "GOES16_CH13", "GOES16_CH14", "GOES16_CH15"],
        "outputs": ["MSG4_CH07", "MSG4_CH09", "MSG4_CH10"],
        "degree": 5,
    },
    # FCI IR8.7/IR10.5/IR12.3 to the ABI ash-RGB bands. Named "_iasi" to
    # distinguish these refits from the original converted coefficients in
    # data/sbaf/mtg1_to_goes16_*.json (see mtg1_to_goes16_provenance.json)
    {
        "name": "mtg1_to_goes16_iasi",
        "inputs": ["MTG1_CH12", "MTG1_CH14", "MTG1_CH15"],
        "outputs": ["GOES16_CH11", "GOES16_CH14", "GOES16_CH15"],
        "degree": 3,
    },
]

SEED = 42
TEST_FRACTION = 0.2


def load_dataset(iasi_dir, columns, subsample):
    """Load and subsample the IASI Parquet dataset in brightness temperature.

    Parameters
    ----------
    iasi_dir : str
        Directory containing the Parquet files.
    columns : list of str
        Band columns to load (e.g. ``"MSG4_CH09"``).
    subsample : int
        Keep every N-th pixel after concatenation.

    Returns
    -------
    df : pandas.DataFrame
        Subsampled dataset with radiances converted to brightness
        temperature, NaN rows dropped. A ``granule`` column holds the
        source file name (without extension) of each row, for grouped
        evaluation; it does not affect the fit.
    n_files : int
        Number of Parquet files read.
    """
    paths = sorted(glob.glob(os.path.join(iasi_dir, "*.parquet")))
    if not paths:
        raise click.ClickException(f"No Parquet files found in {iasi_dir}")

    df = pd.concat(
        [pd.read_parquet(p, columns=columns).assign(
            granule=os.path.splitext(os.path.basename(p))[0])
         for p in paths],
        ignore_index=True,
    )

    for col in columns:
        sensor, channel = col.split("_CH")
        # Non-positive radiances are unphysical; mask them so they are
        # dropped rather than silently converted (a radiance of exactly
        # zero would otherwise map to a finite, bogus temperature)
        radiance = np.where(df[col].values > 0, df[col].values, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            df[col] = RADIANCE2BT[sensor](radiance, int(channel))

    df = df.dropna()
    df = df.iloc[::subsample]
    return df, len(paths)


def granule_date(granule):
    """Return the date of the midpoint of an IASI granule's sensing time.

    The midpoint assigns a granule that starts just before midnight to
    the day it mostly covers, so each sampled day forms one group.

    Parameters
    ----------
    granule : str
        IASI L1C product name, e.g.
        ``"IASI_xxx_1C_M01_20240326233253Z_20240327011453Z_N_O_..."``.

    Returns
    -------
    str
        Date as ``"YYYY-MM-DD"``.
    """
    start, end = (pd.Timestamp(t.rstrip("Z"))
                  for t in granule.split("_")[4:6])
    return (start + (end - start) / 2).strftime("%Y-%m-%d")


def train_test_split(n_samples, test_fraction, seed):
    """Return deterministic train/test index arrays.

    Parameters
    ----------
    n_samples : int
        Total number of samples.
    test_fraction : float
        Fraction of samples assigned to the test set.
    seed : int
        Seed for the random permutation.

    Returns
    -------
    train_idx, test_idx : ndarray
        Disjoint index arrays.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_samples)
    n_test = int(round(n_samples * test_fraction))
    return perm[n_test:], perm[:n_test]


@click.command()
@click.option('--iasi-dir', type=click.Path(exists=True), required=True,
              help='Directory containing Parquet files from create_iasi_dataset.py.')
@click.option('--output-dir', type=click.Path(), default='./data/sbaf/',
              help='Directory to save fitted SBAF JSON files.')
@click.option('--subsample', type=int, default=500,
              help='Keep every N-th pixel (1 = all pixels).')
def main(iasi_dir, output_dir, subsample):
    """Fit polynomial SBAFs from the processed IASI dataset."""
    os.makedirs(output_dir, exist_ok=True)

    columns = sorted({c for fit in FITS for c in fit["inputs"] + fit["outputs"]})
    df, n_files = load_dataset(iasi_dir, columns, subsample)
    print(f"Loaded {n_files} files, {len(df)} samples after subsampling (::{subsample})")

    train_idx, test_idx = train_test_split(len(df), TEST_FRACTION, SEED)

    metrics = {
        "sbaf_version": __version__,
        "n_files": n_files,
        "n_samples": len(df),
        "subsample": subsample,
        "test_fraction": TEST_FRACTION,
        "seed": SEED,
        "models": {},
    }

    for fit in FITS:
        X = df[fit["inputs"]].values
        X_train, X_test = X[train_idx], X[test_idx]

        for output in fit["outputs"]:
            y = df[output].values
            y_train, y_test = y[train_idx], y[test_idx]

            sbaf = SBAF(degree=fit["degree"]).fit(X_train, y_train)

            y_pred = sbaf.predict(X_test)
            rmse = float(np.sqrt(np.mean((y_test - y_pred) ** 2)))
            bias = float(np.mean(y_pred - y_test))
            r2 = float(sbaf.score(X_test, y_test))

            model_name = f"{fit['name']}_{output}_d{fit['degree']}"
            sbaf.save(os.path.join(output_dir, f"{model_name}.json"))
            metrics["models"][model_name] = {
                "inputs": fit["inputs"],
                "output": output,
                "degree": fit["degree"],
                "test_rmse_K": rmse,
                "test_bias_K": bias,
                "test_r2": r2,
            }
            print(f"{model_name}: RMSE = {rmse:.4f} K, bias = {bias:+.4f} K, "
                  f"R2 = {r2:.6f}")

    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved fitted SBAFs and {metrics_path}")


if __name__ == "__main__":
    main()
