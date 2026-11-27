#!/usr/bin/env python
"""Grouped held-out evaluation of the SBAF fits in ``fit_sbafs.py``.

``fit_sbafs.py`` splits the subsampled pixels randomly into train and test
sets, so both sets contain pixels from the same granules and days. This
script re-evaluates every SBAF family in ``fit_sbafs.FITS`` with splits in
which no group is shared between training and test data:

- **granule**: grouped k-fold over the source IASI granules (default 5
  folds, groups balanced by sample count; see
  ``sbaf.model_selection.group_kfold``).
- **month**: leave-one-month-out, with each granule assigned to the
  month of its sensing-time midpoint. The published dataset samples one
  day per season (26/27 Mar, Jun, Sep and Dec 2024; the first granules
  start on the evening of the 26th), so this holds out one sampling day,
  i.e. one season, at a time. It is the stricter test: MetOp-B and MetOp-C share an orbital plane
  and observe nearly the same scenes about 50 min apart, so their
  granules are not independent of each other.

The data loading and subsampling are identical to ``fit_sbafs.py``.
Models are refitted per fold; the committed reference SBAFs and
``metrics.json`` are neither read nor modified. Results go to
``grouped_metrics.json``.

Run with: uv run python scripts/evaluate_sbafs_grouped.py --iasi-dir <parquet dir>
"""

import hashlib
import json
import os

import click
import numpy as np

from sbaf import SBAF, __version__
from sbaf.model_selection import grouped_cross_validate, regression_metrics

from fit_sbafs import FITS, SEED, TEST_FRACTION, granule_date, load_dataset
from fit_sbafs import train_test_split


def _fold_summary(folds_result):
    """Return held-out groups and sample counts per fold."""
    return [{"test_groups": f["test_groups"],
             "n_test": f["test"]["n_samples"],
             "n_train": f["train"]["n_samples"]}
            for f in folds_result]


@click.command()
@click.option('--iasi-dir', type=click.Path(exists=True), required=True,
              help='Directory containing Parquet files from create_iasi_dataset.py.')
@click.option('--output', 'output_path', type=click.Path(), default='./data/sbaf/grouped_metrics.json',
              help='Path of the grouped metrics JSON file.')
@click.option('--subsample', type=int, default=500,
              help='Keep every N-th pixel (1 = all pixels); as in fit_sbafs.py.')
@click.option('--n-granule-folds', type=int, default=5,
              help='Number of folds for the granule-grouped k-fold.')
def main(iasi_dir, output_path, subsample, n_granule_folds):
    """Evaluate the SBAF fits on held-out granules and held-out sampled days (months)."""
    columns = sorted({c for fit in FITS for c in fit["inputs"] + fit["outputs"]})
    df, n_files = load_dataset(iasi_dir, columns, subsample)
    granules = df["granule"].values
    months = np.array([granule_date(g)[:7] for g in granules])
    n_months = len(np.unique(months))
    print(f"Loaded {n_files} files, {len(df)} samples after subsampling "
          f"(::{subsample}), {len(np.unique(granules))} granules, "
          f"{n_months} months ({', '.join(np.unique(months))})")

    # Identify the input dataset: the sorted list of source granules
    granule_list = sorted(set(granules))
    granule_sha = hashlib.sha256("\n".join(granule_list).encode()).hexdigest()

    splits = {
        "granule_kfold": {
            "description": (f"Grouped {n_granule_folds}-fold CV over source "
                            "granules; groups assigned largest-first to the "
                            "smallest fold (sbaf.model_selection.group_kfold)."),
            "groups": granules,
            "n_splits": n_granule_folds,
        },
        "month_holdout": {
            "description": ("Leave-one-month-out CV; each granule assigned to "
                            "the UTC month of its sensing-time midpoint. Each "
                            "month holds one sampled day (one per season)."),
            "groups": months,
            "n_splits": n_months,
        },
    }

    train_idx, test_idx = train_test_split(len(df), TEST_FRACTION, SEED)

    result = {
        "sbaf_version": __version__,
        "description": (
            "Out-of-sample errors of SBAFs refitted with no granule (or no "
            "sampled day/month) shared between training and test data. 'random_split' "
            "repeats the random pixel split of metrics.json for comparison. "
            "Per split, 'pooled' scores every sample with the model of the "
            "fold that held it out; per-fold 'train' metrics are in-sample."
        ),
        "dataset": {
            "n_files": n_files,
            "n_granules": len(granule_list),
            "granules_sha256": granule_sha,
            "granules_sha256_note": "SHA-256 of the sorted granule names joined by newlines",
            "n_samples": len(df),
            "subsample": subsample,
        },
        "random_split": {"test_fraction": TEST_FRACTION, "seed": SEED},
        "splits": {},
        "models": {},
    }

    for fit in FITS:
        X = df[fit["inputs"]].values
        for output in fit["outputs"]:
            y = df[output].values
            model_name = f"{fit['name']}_{output}_d{fit['degree']}"
            entry = {"inputs": fit["inputs"], "output": output,
                     "degree": fit["degree"]}

            sbaf = SBAF(degree=fit["degree"]).fit(X[train_idx], y[train_idx])
            entry["random_split"] = {
                "train": regression_metrics(y[train_idx], sbaf.predict(X[train_idx])),
                "test": regression_metrics(y[test_idx], sbaf.predict(X[test_idx])),
            }

            line = [f"{model_name}: random {entry['random_split']['test']['rmse_K']:.4f}"]
            for split_name, split in splits.items():
                cv = grouped_cross_validate(
                    lambda: SBAF(degree=fit["degree"]), X, y,
                    split["groups"], split["n_splits"])
                if split_name not in result["splits"]:
                    result["splits"][split_name] = {
                        "description": split["description"],
                        "n_splits": split["n_splits"],
                        "folds": _fold_summary(cv["folds"]),
                    }
                for fold in cv["folds"]:
                    del fold["test_groups"]  # recorded once under "splits"
                entry[split_name] = cv
                line.append(f"{split_name} {cv['pooled']['rmse_K']:.4f} "
                            f"(max fold {cv['test_rmse_K_max']:.4f})")

            result["models"][model_name] = entry
            print(", ".join(line) + " K RMSE")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
