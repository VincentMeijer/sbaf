"""Tests for grouped held-out evaluation (sbaf.model_selection)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

from sbaf import SBAF
from sbaf.model_selection import (group_kfold, grouped_cross_validate,
                                  regression_metrics)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from fit_sbafs import granule_date, load_dataset


@pytest.fixture
def synthetic():
    """Small dataset: 7 groups of unequal size with a group-specific offset."""
    rng = np.random.default_rng(0)
    sizes = [30, 25, 20, 20, 15, 10, 5]
    groups = np.repeat([f"g{i}" for i in range(len(sizes))], sizes)
    X = rng.uniform(200.0, 300.0, size=(len(groups), 2))
    offset = {f"g{i}": 0.1 * i for i in range(len(sizes))}
    y = (0.9 * X[:, 0] + 0.1 * X[:, 1] + 5.0
         + np.array([offset[g] for g in groups])
         + rng.normal(0.0, 0.05, len(groups)))
    return X, y, groups


@pytest.mark.parametrize("n_splits", [2, 3, 5, 7])
def test_group_kfold_disjoint_groups(synthetic, n_splits):
    _, _, groups = synthetic
    folds = group_kfold(groups, n_splits)
    assert len(folds) == n_splits

    test_sets = []
    for train_idx, test_idx in folds:
        # No group in both the training and the test set of a fold
        assert set(groups[train_idx]).isdisjoint(groups[test_idx])
        # Train and test together cover every sample exactly once
        assert len(train_idx) + len(test_idx) == len(groups)
        assert np.array_equal(np.sort(np.concatenate([train_idx, test_idx])),
                              np.arange(len(groups)))
        test_sets.append(test_idx)

    # Test sets partition the samples; each group is held out exactly once
    all_test = np.concatenate(test_sets)
    assert np.array_equal(np.sort(all_test), np.arange(len(groups)))
    held_out = [g for _, t in folds for g in np.unique(groups[t])]
    assert sorted(held_out) == sorted(set(groups))


def test_group_kfold_balanced_and_deterministic(synthetic):
    _, _, groups = synthetic
    folds = group_kfold(groups, 3)
    # Group sizes 30,25,20,20,15,10,5, largest first to the smallest fold:
    # 30->f0, 25->f1, 20->f2, 20->f2 (40), 15->f1 (40), 10->f0 (40), 5->f0
    sizes = [len(t) for _, t in folds]
    assert sizes == [45, 40, 40]
    again = group_kfold(groups, 3)
    for (a_tr, a_te), (b_tr, b_te) in zip(folds, again):
        assert np.array_equal(a_tr, b_tr) and np.array_equal(a_te, b_te)
    # Order of samples does not change which groups go together
    perm = np.random.default_rng(1).permutation(len(groups))
    shuffled = group_kfold(groups[perm], 3)
    assert ([sorted(set(groups[t])) for _, t in folds]
            == [sorted(set(groups[perm][t])) for _, t in shuffled])


def test_leave_one_group_out(synthetic):
    _, _, groups = synthetic
    folds = group_kfold(groups, len(set(groups)))
    assert all(len(set(groups[t])) == 1 for _, t in folds)


@pytest.mark.parametrize("n_splits", [1, 8])
def test_group_kfold_invalid_n_splits(synthetic, n_splits):
    _, _, groups = synthetic
    with pytest.raises(ValueError):
        group_kfold(groups, n_splits)


def test_regression_metrics():
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.5, 2.0, 2.5, 5.0])
    m = regression_metrics(y_true, y_pred)
    # residuals 0.5, 0, -0.5, 1
    assert m["bias_K"] == pytest.approx(0.25)
    assert m["rmse_K"] == pytest.approx(np.sqrt(1.5 / 4))
    assert m["r2"] == pytest.approx(1 - 1.5 / 5.0)
    assert m["n_samples"] == 4


def test_grouped_cross_validate_matches_manual(synthetic):
    X, y, groups = synthetic
    cv = grouped_cross_validate(lambda: SBAF(degree=1), X, y, groups, 3)

    y_oof = np.empty_like(y)
    for k, (train_idx, test_idx) in enumerate(group_kfold(groups, 3)):
        model = SBAF(degree=1).fit(X[train_idx], y[train_idx])
        y_oof[test_idx] = model.predict(X[test_idx])
        resid = y_oof[test_idx] - y[test_idx]
        fold = cv["folds"][k]
        assert fold["test_groups"] == sorted(set(groups[test_idx]))
        assert fold["test"]["rmse_K"] == pytest.approx(np.sqrt(np.mean(resid ** 2)))
        assert fold["test"]["bias_K"] == pytest.approx(np.mean(resid))
        assert fold["train"]["n_samples"] == len(train_idx)
        train_resid = model.predict(X[train_idx]) - y[train_idx]
        assert fold["train"]["rmse_K"] == pytest.approx(
            np.sqrt(np.mean(train_resid ** 2)))

    pooled = cv["pooled"]
    assert pooled["n_samples"] == len(y)
    assert pooled["rmse_K"] == pytest.approx(np.sqrt(np.mean((y_oof - y) ** 2)))
    assert pooled["bias_K"] == pytest.approx(np.mean(y_oof - y))
    assert cv["test_rmse_K_max"] == max(f["test"]["rmse_K"] for f in cv["folds"])


def test_grouped_error_exceeds_in_sample(synthetic):
    # Group offsets are not predictable from X, so held-out groups must
    # show a larger error than the in-sample fit
    X, y, groups = synthetic
    cv = grouped_cross_validate(lambda: SBAF(degree=1), X, y, groups, 7)
    assert cv["pooled"]["rmse_K"] > np.mean(
        [f["train"]["rmse_K"] for f in cv["folds"]])


def test_granule_date_uses_midpoint():
    name = "IASI_xxx_1C_M01_20240326233253Z_20240327011453Z_N_O_20240327002454Z"
    assert granule_date(name) == "2024-03-27"
    name = "IASI_xxx_1C_M03_20240627103600Z_20240627121455Z_N_O_20240627121402Z"
    assert granule_date(name) == "2024-06-27"


def test_load_dataset_keeps_granule(tmp_path):
    pytest.importorskip("pyarrow")
    names = ["IASI_xxx_1C_M01_20240327011453Z_20240327025653Z_N_O_1Z",
             "IASI_xxx_1C_M03_20240627103600Z_20240627121455Z_N_O_2Z"]
    for i, name in enumerate(names):
        pd.DataFrame({"GOES16_CH13": [1.0 + i, 1.1 + i, 1.2 + i]}).to_parquet(
            tmp_path / f"{name}.parquet")
    df, n_files = load_dataset(str(tmp_path), ["GOES16_CH13"], subsample=1)
    assert n_files == 2
    assert df["granule"].tolist() == [names[0]] * 3 + [names[1]] * 3
    assert np.all(np.isfinite(df["GOES16_CH13"].values))
