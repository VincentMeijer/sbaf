"""Golden-value tests for the MTG-FCI to GOES-ABI SBAFs in data/sbaf/.

The reference values were computed with the original scikit-learn
implementation (PolynomialFeatures(degree=3, include_bias=False) +
linear coefficients); the JSON files must keep reproducing them exactly.
"""
import os
import sys

import numpy as np
import pytest

from sbaf import SBAF

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from apply_sbaf_mtg_fci import apply_sbafs, load_mtg_to_goes_sbafs

SBAF_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "sbaf")

# Inputs: (ir87, ir105, ir123) brightness temperatures in K
GOLDEN_IN = np.array([
    [260.0, 270.0, 265.0],
    [220.0, 230.0, 228.0],
    [290.0, 295.0, 292.0],
])

GOLDEN_OUT = {
    "GOES16_CH11": [262.344248252979, 224.14956363022793, 288.7095368661685],
    "GOES16_CH14": [267.77219637687085, 227.0070305688132, 294.047179434041],
    "GOES16_CH15": [264.1126618720791, 227.15277912126885, 290.75940464430096],
}


def test_golden_values():
    for band, expected in GOLDEN_OUT.items():
        sbaf = SBAF.load(os.path.join(SBAF_DIR, f"mtg1_to_goes16_{band}_d3.json"))
        pred = sbaf.predict(GOLDEN_IN)
        assert pytest.approx(expected, abs=1e-8) == pred


def test_apply_sbafs_preserves_shape_and_nan():
    ir87 = np.full((4, 5), 260.0)
    ir105 = np.full((4, 5), 270.0)
    ir123 = np.full((4, 5), 265.0)
    ir87[1, 2] = np.nan

    # "original" variant so outputs can be checked against the golden values
    sbafs = load_mtg_to_goes_sbafs(variant="original")
    ch11, ch14, ch15 = apply_sbafs(ir87, ir105, ir123, sbafs=sbafs)

    for out, band in zip((ch11, ch14, ch15), GOLDEN_OUT):
        assert out.shape == (4, 5)
        assert np.isnan(out[1, 2])
        assert pytest.approx(GOLDEN_OUT[band][0], abs=1e-8) == out[0, 0]


def test_loaded_sbafs_are_degree_3():
    for variant in ("iasi", "original"):
        for sbaf in load_mtg_to_goes_sbafs(variant=variant).values():
            assert sbaf.degree == 3
            assert sbaf.n_features_in_ == 3


def test_default_variant_is_iasi_refit():
    """The default SBAFs must be the IASI refits: the apply script feeds
    satpy-produced (correctly converted) FCI BTs, which the original
    coefficients are not consistent with."""
    default = load_mtg_to_goes_sbafs()
    iasi = load_mtg_to_goes_sbafs(variant="iasi")
    for band in GOLDEN_OUT:
        assert np.array_equal(default[band].coef_, iasi[band].coef_)


@pytest.mark.parametrize("variant", ["iasii", "IASI", "", None, "legacy"])
def test_unknown_variant_raises_before_loading(variant, tmp_path):
    # tmp_path holds no JSON files, so a FileNotFoundError would mean the
    # variant was not validated before loading.
    with pytest.raises(ValueError, match="Unknown SBAF variant"):
        load_mtg_to_goes_sbafs(sbaf_dir=str(tmp_path), variant=variant)


def test_default_variant_is_iasi():
    default = load_mtg_to_goes_sbafs()
    iasi = load_mtg_to_goes_sbafs(variant="iasi")
    original = load_mtg_to_goes_sbafs(variant="original")
    for band in default:
        assert np.array_equal(default[band].predict(GOLDEN_IN),
                              iasi[band].predict(GOLDEN_IN))
        assert not np.allclose(default[band].predict(GOLDEN_IN),
                               original[band].predict(GOLDEN_IN))
