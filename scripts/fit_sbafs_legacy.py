#!/usr/bin/env python
"""Re-run the HISTORICAL MTG-FCI to GOES-ABI SBAF fit, including its bug.

Reproduces the pipeline that produced ``data/sbaf/mtg1_to_goes16_*_d3.json``
(the original coefficients), as recovered from the original fitting notebook:

1. Load all IASI Parquet files (data/iasi_products.txt granules), sorted.
2. ``dropna`` on the raw radiances.
3. Convert GOES radiances to BT with ``sbaf.abi``.
4. Convert FCI radiances to BT with the operational L1C coefficients of
   2025-07-11T07:00 — using the FLAWED formula of the original code::

       BT = c2*vc / (a * log((1 + c1*vc**3) / L)) - b/a     # historical bug

   instead of the correct ``log(1 + c1*vc**3 / L)``. The bug inflates FCI
   BTs by up to ~1.9 K and is reproduced here deliberately.
5. Keep rows with all fit-column BTs in (150, 350) K; subsample ::500.
6. ``train_test_split(test_size=0.2, random_state=42)``; fit sklearn
   ``LinearRegression`` on degree-3 ``PolynomialFeatures`` (no bias).
7. Save one SBAF JSON per output channel and verify the predictions
   against the committed originals.
8. Write test-set metrics (``--metrics-out``): RMSE and bias of the FCI
   band itself (no SBAF), the committed original SBAFs, and this refit,
   all on the same held-out 20 %, next to the values the original
   notebook printed. A second set (``corrected_bt``) evaluates the no-SBAF
   baseline and the original SBAFs on the same test rows with FCI BTs from
   the correct formula (``sbaf.fci.radiance2BT``), i.e. as they would be
   used with satpy/PUG-converted FCI data. ``ash_btd`` gives the same
   comparison for the ash RGB brightness temperature differences
   (T12.3 - T11.2 and T11.2 - T8.4).

EXACTNESS: the committed originals are the bit-exact preservation of the
historical coefficients (converted with <1e-9 K error). This refit cannot
be bit-identical to them: the original session's exact row selection was
lost, and the unstandardized degree-3 design matrix is ill-conditioned, so
equally-valid clean subsets yield fits differing by ~0.05 K (median) and
up to ~2.5 K at the sparse edges of the 150-350 K domain. The verification
step reports the achieved agreement against those tolerances.

Requires: uv sync --extra legacy
"""

import glob
import json
import os
from itertools import combinations_with_replacement

import click
import numpy as np
import pandas as pd

from sbaf import SBAF, abi, fci

# Operational FCI L1C conversion coefficients (a, b, vc) extracted from the
# MTG FCI L1C files of 2025-07-11T07:00 (per-channel netCDF attributes)
FCI_L1C_COEFFS = {
    "MTG1_CH10": (0.993518590927124, 3.4607369899749756, 1603.5819091796875),
    "MTG1_CH11": (0.9991138577461243, 0.4422863721847534, 1349.646484375),
    "MTG1_CH12": (0.9995022416114807, 0.2201579511165619, 1143.9576416015625),
    "MTG1_CH13": (0.9997828006744385, 0.08755578100681305, 1035.3956298828125),
    "MTG1_CH14": (0.999032199382782, 0.36442750692367554, 949.9734497070312),
    "MTG1_CH15": (0.9995448589324951, 0.14765778183937073, 813.1241455078125),
    "MTG1_CH16": (0.9994872808456421, 0.15411429107189178, 753.2736206054688),
}
C1 = 1.1910429748240858e-05
C2 = 1.4387749433517456

INPUTS = ["MTG1_CH12", "MTG1_CH14", "MTG1_CH15"]
OUTPUTS = ["GOES16_CH11", "GOES16_CH13", "GOES16_CH14", "GOES16_CH15"]
DEGREE = 3
SUBSAMPLE = 500
BT_MIN, BT_MAX = 150.0, 350.0

# FCI band used as the "no SBAF" stand-in for each GOES band
NO_SBAF_INPUT = {
    "GOES16_CH11": "MTG1_CH12",  # 8.4 um <- 8.7 um
    "GOES16_CH14": "MTG1_CH14",  # 11.2 um <- 10.5 um
    "GOES16_CH15": "MTG1_CH15",  # 12.3 um <- 12.3 um
}

# Values printed by the original notebook ("Fit SBAFs.ipynb", fit cell at
# execution count 122, whose model has the committed intercepts). Its
# no-SBAF RMSE was computed over all rows rather than the test set.
NOTEBOOK_RECORDED = {
    "sbaf_test_rmse_K": {"GOES16_CH11": 0.19032594, "GOES16_CH13": 0.06925109,
                         "GOES16_CH14": 0.13238579, "GOES16_CH15": 0.01922137},
    "no_sbaf_all_rows_rmse_K": {"GOES16_CH11": 0.961340, "GOES16_CH14": 1.245901,
                                "GOES16_CH15": 0.888123},
}

# Achieved-agreement tolerances vs the committed originals (see module
# docstring); verification fails if these are exceeded. Gated on the
# median and 99th percentile: rare off-manifold points (exotic BTD
# combinations where neither fit had meaningful data) can deviate by a
# few K and are reported but not gated.
TOL_MEDIAN_K = 0.15
TOL_P99_K = 0.75


def buggy_fci_radiance2BT(radiance, column):
    """The historical, flawed FCI radiance-to-BT conversion.

    Deliberately reproduces the original parenthesization bug
    (``(1 + c1*vc**3) / L`` instead of ``1 + c1*vc**3 / L``); do NOT use
    for anything except reproducing the historical SBAFs.
    """
    a, b, vc = FCI_L1C_COEFFS[column]
    return C2 * vc / (a * np.log((1 + C1 * vc ** 3) / radiance)) - b / a


def sklearn_powers(n_features, degree):
    """Exponent matrix in sklearn PolynomialFeatures order, constant first."""
    powers = [[0] * n_features]
    for d in range(1, degree + 1):
        for combo in combinations_with_replacement(range(n_features), d):
            row = [0] * n_features
            for idx in combo:
                row[idx] += 1
            powers.append(row)
    return np.array(powers)


def to_sbaf_json(coef, intercept, path):
    """Save sklearn (coef, intercept) as an identity-standardized SBAF."""
    import json
    data = {
        "degree": DEGREE,
        "coef": [float(intercept)] + [float(c) for c in coef],
        "powers": sklearn_powers(len(INPUTS), DEGREE).tolist(),
        "input_mean": [0.0] * len(INPUTS),
        "input_std": [1.0] * len(INPUTS),
        "output_mean": 0.0,
        "output_std": 1.0,
        "n_features_in": len(INPUTS),
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


@click.command()
@click.option('--iasi-dir', type=click.Path(exists=True), required=True,
              help='Directory containing Parquet files from create_iasi_dataset.py.')
@click.option('--output-dir', type=click.Path(), default='./data/sbaf/legacy_refit/',
              help='Directory to save the refit SBAF JSON files.')
@click.option('--reference-dir', type=click.Path(exists=True), default='./data/sbaf/',
              help='Directory holding the committed original SBAFs to verify against.')
@click.option('--metrics-out', type=click.Path(),
              default='./data/sbaf/mtg1_to_goes16_metrics.json',
              help='JSON file for the test-set RMSE/bias table.')
def main(iasi_dir, output_dir, reference_dir, metrics_out):
    """Re-run the historical (bug-included) MTG-to-GOES SBAF fit and verify."""
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.model_selection import train_test_split
    from sklearn import linear_model

    os.makedirs(output_dir, exist_ok=True)

    paths = np.sort(glob.glob(os.path.join(iasi_dir, "*.parquet")))
    if len(paths) == 0:
        raise click.ClickException(f"No Parquet files found in {iasi_dir}")
    df = pd.concat([pd.read_parquet(p) for p in paths])
    df = df.dropna()
    print(f"Loaded {len(paths)} files, {len(df)} rows after dropna")

    with np.errstate(all='ignore'):
        for c in OUTPUTS:
            df[c] = abi.radiance2BT(df[c], int(c[-2:]))
        for c in INPUTS:
            # Correct BTs of the same radiances, for the corrected_bt metrics
            df[c + "_correct"] = fci.radiance2BT(df[c].values, int(c[-2:]))
            df[c] = buggy_fci_radiance2BT(df[c].values, c)

    fitcols = INPUTS + OUTPUTS
    sane = ((df[fitcols] > BT_MIN).all(axis=1)
            & (df[fitcols] < BT_MAX).all(axis=1)).values
    X = df[INPUTS].values[sane][::SUBSAMPLE]
    y = df[OUTPUTS].values[sane][::SUBSAMPLE]
    X_correct = df[[c + "_correct" for c in INPUTS]].values[sane][::SUBSAMPLE]
    print(f"Fitting on {X.shape[0]} samples (::{SUBSAMPLE}, "
          f"BT in ({BT_MIN:.0f}, {BT_MAX:.0f}) K)")

    poly = PolynomialFeatures(degree=DEGREE, interaction_only=False,
                              include_bias=False)
    X_p = poly.fit_transform(X)
    # Split row indices so the test rows of X (raw BTs) are also known
    idx_train, idx_test = train_test_split(np.arange(len(X)), test_size=0.2,
                                           random_state=42)
    X_train_p, y_train = X_p[idx_train], y[idx_train]
    # Ordinary least squares: minimizes the sum of squared BT residuals
    model = linear_model.LinearRegression().fit(X_train_p, y_train)

    for j, band in enumerate(OUTPUTS):
        to_sbaf_json(model.coef_[j], model.intercept_[j],
                     os.path.join(output_dir, f"mtg1_to_goes16_{band}_d{DEGREE}.json"))
    print(f"Saved refit SBAFs to {output_dir}")

    # Verify against the committed originals (CH13 has no committed original)
    failed = False
    for band in ["GOES16_CH11", "GOES16_CH14", "GOES16_CH15"]:
        ref = SBAF.load(os.path.join(reference_dir,
                                     f"mtg1_to_goes16_{band}_d{DEGREE}.json"))
        new = SBAF.load(os.path.join(output_dir,
                                     f"mtg1_to_goes16_{band}_d{DEGREE}.json"))
        dev = np.abs(new.predict(X) - ref.predict(X))
        p50, p99 = np.percentile(dev, [50, 99])
        ok = p50 <= TOL_MEDIAN_K and p99 <= TOL_P99_K
        failed |= not ok
        print(f"{band}: |refit - original| median {p50:.4f} K, "
              f"p99 {p99:.4f} K (max {dev.max():.3f} K) "
              f"-> {'OK' if ok else 'FAIL'}")

    # Test-set metrics: no SBAF vs committed original vs this refit
    X_test, y_test = X[idx_test], y[idx_test]

    def stats(pred, truth):
        err = pred - truth
        return {"rmse_K": float(np.sqrt(np.mean(err ** 2))),
                "bias_K": float(np.mean(err))}

    metrics = {
        "description": "Historical (flawed FCI BT formula) MTG1->GOES16 SBAFs: "
                       "test-set errors against IASI-simulated GOES BTs. "
                       "Written by scripts/fit_sbafs_legacy.py.",
        "n_samples": int(len(X)),
        "n_train": int(len(idx_train)),
        "n_test": int(len(idx_test)),
        "test_fraction": 0.2,
        "split": "random split of IASI pixels (sklearn train_test_split, "
                 "random_state=42) after keeping every 500th pixel",
        "fit": "ordinary least squares (sklearn LinearRegression) on degree-3 "
               "polynomial features: minimizes the sum of squared BT residuals",
        "models": {},
        "corrected_bt": "models[band].corrected_bt: same test rows, but FCI "
                        "BTs from the correct formula (sbaf.fci.radiance2BT) "
                        "fed to the no-SBAF baseline and the original SBAFs",
        "notebook_recorded": NOTEBOOK_RECORDED,
    }
    print(f"\nTest set ({len(idx_test)} of {len(X)} samples): RMSE (bias) in K")
    print(f"{'band':12s} {'no SBAF':>16s} {'original SBAF':>16s} {'refit':>16s}")
    for j, band in enumerate(OUTPUTS):
        row = {"refit": stats(model.predict(X_p[idx_test])[:, j], y_test[:, j])}
        if band in NO_SBAF_INPUT:
            fci_bt = X_test[:, INPUTS.index(NO_SBAF_INPUT[band])]
            row["no_sbaf"] = {"input": NO_SBAF_INPUT[band], **stats(fci_bt, y_test[:, j])}
            ref = SBAF.load(os.path.join(reference_dir,
                                         f"mtg1_to_goes16_{band}_d{DEGREE}.json"))
            row["original_sbaf"] = stats(ref.predict(X_test), y_test[:, j])
            # Same rows, FCI BTs from the correct formula
            fci_ok = X_correct[idx_test][:, INPUTS.index(NO_SBAF_INPUT[band])]
            row["corrected_bt"] = {
                "no_sbaf": {"input": NO_SBAF_INPUT[band],
                            **stats(fci_ok, y_test[:, j])},
                "original_sbaf": stats(ref.predict(X_correct[idx_test]), y_test[:, j]),
            }
        metrics["models"][band] = row
        cells = [row.get(k) for k in ("no_sbaf", "original_sbaf", "refit")]
        print(f"{band:12s} " + " ".join(
            f"{c['rmse_K']:7.4f} ({c['bias_K']:+.3f})" if c else f"{'-':>16s}"
            for c in cells))

    print("\nSame test set, FCI BTs from the CORRECT formula: RMSE (bias) in K")
    print(f"{'band':12s} {'no SBAF':>16s} {'original SBAF':>16s}")
    for band in NO_SBAF_INPUT:
        c = metrics["models"][band]["corrected_bt"]
        print(f"{band:12s} " + " ".join(
            f"{c[k]['rmse_K']:7.4f} ({c[k]['bias_K']:+.3f})"
            for k in ("no_sbaf", "original_sbaf")))

    # Ash RGB brightness temperature differences on the same test rows:
    # red = T12.3 - T11.2 (ABI 15 - 14), green = T11.2 - T8.4 (ABI 14 - 11)
    refs = {b: SBAF.load(os.path.join(reference_dir,
                                      f"mtg1_to_goes16_{b}_d{DEGREE}.json"))
            for b in NO_SBAF_INPUT}

    def as_goes(X_in, use_sbaf):
        """GOES-band BTs from FCI inputs, with or without the original SBAFs."""
        if use_sbaf:
            return {b: refs[b].predict(X_in) for b in NO_SBAF_INPUT}
        return {b: X_in[:, INPUTS.index(c)] for b, c in NO_SBAF_INPUT.items()}

    def btds(bt):
        return {"red_T12.3-T11.2": bt["GOES16_CH15"] - bt["GOES16_CH14"],
                "green_T11.2-T8.4": bt["GOES16_CH14"] - bt["GOES16_CH11"]}

    truth = btds({b: y_test[:, OUTPUTS.index(b)] for b in NO_SBAF_INPUT})
    cases = {
        "no_sbaf_flawed_bt": as_goes(X_test, False),
        "original_sbaf_flawed_bt": as_goes(X_test, True),
        "no_sbaf_correct_bt": as_goes(X_correct[idx_test], False),
        "original_sbaf_correct_bt": as_goes(X_correct[idx_test], True),
    }
    metrics["ash_btd"] = {
        name: {case: stats(btds(bt)[name], truth[name])
               for case, bt in cases.items()}
        for name in truth
    }
    print("\nAsh RGB BTDs, same test set: RMSE (bias) in K")
    print(f"{'BTD':18s} " + " ".join(f"{c:>24s}" for c in cases))
    for name, row in metrics["ash_btd"].items():
        print(f"{name:18s} " + " ".join(
            f"{row[c]['rmse_K']:15.4f} ({row[c]['bias_K']:+.3f})" for c in cases))
    os.makedirs(os.path.dirname(os.path.abspath(metrics_out)), exist_ok=True)
    with open(metrics_out, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved test-set metrics to {metrics_out}")

    if failed:
        raise click.ClickException(
            "Refit deviates from the committed originals beyond the "
            "documented tolerances; see module docstring.")
    print("Verification passed: historical pipeline reproduced within "
          "documented tolerances.")


if __name__ == "__main__":
    main()
