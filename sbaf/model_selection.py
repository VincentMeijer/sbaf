"""Grouped cross-validation helpers for evaluating fitted SBAFs.

Pixels from the same IASI granule (or the same day) are strongly
correlated, so a random pixel-level train/test split measures how well an
SBAF interpolates within the sampled scenes rather than how well it
generalises to unseen scenes. The functions here split by group (e.g.
granule or date) so that no group contributes to both the training and
the test set of a fold.
"""

import numpy as np


def group_kfold(groups, n_splits):
    """Split sample indices into folds with disjoint groups.

    Groups are assigned to folds greedily, largest group first, each to
    the fold that currently holds the fewest samples (ties go to the
    lowest fold index; equal-sized groups are taken in sorted order).
    This balances fold sizes like scikit-learn's ``GroupKFold`` and is
    fully deterministic.

    Parameters
    ----------
    groups : array_like of shape (n_samples,)
        Group label of each sample (any sortable type, e.g. granule name
        or date string).
    n_splits : int
        Number of folds. Must be at least 2 and at most the number of
        distinct groups. Setting it to the number of distinct groups
        gives leave-one-group-out.

    Returns
    -------
    folds : list of tuple of ndarray
        One ``(train_idx, test_idx)`` pair per fold. The test sets
        partition ``range(n_samples)``; each group appears in exactly one
        test set and never in the training set of the same fold.

    Raises
    ------
    ValueError
        If `n_splits` is smaller than 2 or larger than the number of
        distinct groups.

    Examples
    --------
    >>> folds = group_kfold(["a", "a", "b", "c"], n_splits=2)
    >>> [test.tolist() for _, test in folds]
    [[0, 1], [2, 3]]
    """
    groups = np.asarray(groups)
    unique, inverse, counts = np.unique(groups, return_inverse=True,
                                        return_counts=True)
    if n_splits < 2:
        raise ValueError(f"n_splits must be at least 2, got {n_splits}")
    if n_splits > len(unique):
        raise ValueError(f"n_splits={n_splits} exceeds the number of "
                         f"distinct groups ({len(unique)})")

    # Largest groups first; the stable sort keeps np.unique's sorted
    # order among groups of equal size
    order = np.argsort(-counts, kind="stable")
    fold_of_group = np.empty(len(unique), dtype=int)
    fold_sizes = np.zeros(n_splits, dtype=int)
    for g in order:
        fold = int(np.argmin(fold_sizes))
        fold_of_group[g] = fold
        fold_sizes[fold] += counts[g]

    fold_of_sample = fold_of_group[inverse]
    all_idx = np.arange(len(groups))
    return [(all_idx[fold_of_sample != k], all_idx[fold_of_sample == k])
            for k in range(n_splits)]


def regression_metrics(y_true, y_pred):
    """Compute RMSE, bias, and R² of predictions.

    Parameters
    ----------
    y_true : array_like of shape (n_samples,)
        Reference values.
    y_pred : array_like of shape (n_samples,)
        Predicted values.

    Returns
    -------
    dict
        ``rmse_K``, ``bias_K`` (mean of ``y_pred - y_true``, the same
        sign convention as ``data/sbaf/metrics.json``), ``r2`` and
        ``n_samples``.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    residual = y_pred - y_true
    ss_res = np.sum(residual ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return {
        "rmse_K": float(np.sqrt(np.mean(residual ** 2))),
        "bias_K": float(np.mean(residual)),
        "r2": float(1.0 - ss_res / ss_tot),
        "n_samples": int(len(y_true)),
    }


def grouped_cross_validate(make_estimator, X, y, groups, n_splits):
    """Evaluate an estimator with grouped k-fold cross-validation.

    Parameters
    ----------
    make_estimator : callable
        Called without arguments to create a fresh, unfitted estimator
        with ``fit(X, y)`` and ``predict(X)`` methods (e.g.
        ``lambda: SBAF(degree=3)``).
    X : ndarray of shape (n_samples, n_features)
        Input features.
    y : ndarray of shape (n_samples,)
        Target values.
    groups : array_like of shape (n_samples,)
        Group label of each sample; see `group_kfold`.
    n_splits : int
        Number of folds; see `group_kfold`.

    Returns
    -------
    dict
        ``"pooled"``: out-of-fold metrics over all samples, each
        predicted by the model of the fold that held it out.
        ``"folds"``: per fold, the held-out groups and the training
        (in-sample) and test (out-of-sample) metrics.
        ``"test_rmse_K_mean"``, ``"test_rmse_K_max"``,
        ``"test_bias_K_max_abs"``: summaries over folds.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    groups = np.asarray(groups)

    y_oof = np.empty_like(y)
    folds = []
    for train_idx, test_idx in group_kfold(groups, n_splits):
        model = make_estimator().fit(X[train_idx], y[train_idx])
        y_oof[test_idx] = model.predict(X[test_idx])
        folds.append({
            "test_groups": sorted(str(g) for g in np.unique(groups[test_idx])),
            "train": regression_metrics(y[train_idx],
                                        model.predict(X[train_idx])),
            "test": regression_metrics(y[test_idx], y_oof[test_idx]),
        })

    test_rmse = [f["test"]["rmse_K"] for f in folds]
    test_bias = [f["test"]["bias_K"] for f in folds]
    return {
        "pooled": regression_metrics(y, y_oof),
        "test_rmse_K_mean": float(np.mean(test_rmse)),
        "test_rmse_K_max": float(np.max(test_rmse)),
        "test_bias_K_max_abs": float(np.max(np.abs(test_bias))),
        "folds": folds,
    }
