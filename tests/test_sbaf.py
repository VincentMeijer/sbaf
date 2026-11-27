import os
import tempfile

import numpy as np
import pytest

from sbaf.sbaf import SBAF


def test_fit_linear():
    """Fit a linear SBAF and verify predictions."""
    rng = np.random.default_rng(42)
    X = rng.uniform(200, 300, size=(100, 2))
    y = 0.5 * X[:, 0] + 0.3 * X[:, 1] + 10.0

    sbaf = SBAF(degree=1)
    result = sbaf.fit(X, y)

    # fit returns self
    assert result is sbaf
    assert sbaf.n_features_in_ == 2
    assert sbaf.coef_.shape[0] == 3  # 1 + 2 linear terms

    y_pred = sbaf.predict(X)
    assert pytest.approx(y, abs=1e-8) == y_pred


def test_fit_quadratic():
    """Fit a degree-2 SBAF on a quadratic relationship."""
    rng = np.random.default_rng(123)
    X = rng.uniform(200, 300, size=(200, 1))
    y = 2.0 * X[:, 0] ** 2 - 3.0 * X[:, 0] + 100.0

    sbaf = SBAF(degree=2)
    sbaf.fit(X, y)

    y_pred = sbaf.predict(X)
    assert pytest.approx(y, abs=1e-4) == y_pred


def test_score():
    """Score should be ~1.0 on perfect polynomial data."""
    rng = np.random.default_rng(7)
    X = rng.uniform(200, 300, size=(100, 2))
    y = 0.5 * X[:, 0] + 0.3 * X[:, 1] + 10.0

    sbaf = SBAF(degree=1)
    sbaf.fit(X, y)

    r2 = sbaf.score(X, y)
    assert pytest.approx(r2, abs=1e-10) == 1.0


def test_save_load_roundtrip():
    """Save and load should preserve predictions."""
    rng = np.random.default_rng(99)
    X = rng.uniform(200, 300, size=(50, 3))
    y = X[:, 0] + 2.0 * X[:, 1] - 0.5 * X[:, 2]

    sbaf = SBAF(degree=2)
    sbaf.fit(X, y)
    y_pred_before = sbaf.predict(X)

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = f.name

    try:
        sbaf.save(path)
        loaded = SBAF.load(path)
        y_pred_after = loaded.predict(X)
        assert pytest.approx(y_pred_before) == y_pred_after
        assert loaded.degree == sbaf.degree
        assert loaded.n_features_in_ == sbaf.n_features_in_
    finally:
        os.remove(path)


def test_1d_input():
    """SBAF should handle 1D input arrays."""
    X = np.array([200.0, 220.0, 240.0, 260.0, 280.0])
    y = 1.5 * X + 10.0

    sbaf = SBAF(degree=1)
    sbaf.fit(X, y)

    y_pred = sbaf.predict(X)
    assert pytest.approx(y, abs=1e-8) == y_pred


def _fit_multifeature():
    rng = np.random.default_rng(0)
    X = rng.uniform(200, 300, size=(50, 3))
    y = X.sum(axis=1) / 3.0
    return SBAF(degree=1).fit(X, y)


@pytest.mark.parametrize("X", [[[260.0]], [[260.0, 270.0]], [[260.0, 270.0, 265.0, 250.0]]])
def test_predict_rejects_wrong_feature_count(X):
    """Missing or extra channels raise instead of broadcasting (issue #1)."""
    sbaf = _fit_multifeature()
    with pytest.raises(ValueError, match="features"):
        sbaf.predict(X)


def test_predict_rejects_1d_input_for_multifeature_model():
    """1D input to a multifeature model is ambiguous and raises (issue #1)."""
    sbaf = _fit_multifeature()
    with pytest.raises(ValueError, match="1D"):
        sbaf.predict([260.0, 270.0, 265.0])


def test_predict_rejects_3d_input():
    sbaf = _fit_multifeature()
    with pytest.raises(ValueError, match="3D"):
        sbaf.predict(np.ones((2, 2, 3)))


def test_predict_valid_shapes():
    """Valid multifeature and single-feature (1D or 2D) input still works."""
    sbaf = _fit_multifeature()
    assert sbaf.predict([[260.0, 270.0, 265.0]]).shape == (1,)

    rng = np.random.default_rng(1)
    x = rng.uniform(200, 300, size=40)
    single = SBAF(degree=1).fit(x, 2.0 * x + 1.0)
    np.testing.assert_allclose(single.predict(x), single.predict(x[:, None]))
    with pytest.raises(ValueError, match="features"):
        single.predict(np.column_stack([x, x]))
