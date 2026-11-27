import pytest

from sbaf.seviri import radiance2BT, BT2radiance, MSG4_PLANCK_COEFFS


def test_radiance_BT_conversion():
    # Assert identity map for all IR bands (4 - 11)
    for band_id in MSG4_PLANCK_COEFFS:
        BT = 230.0
        BT_hat = radiance2BT(BT2radiance(BT, band_id), band_id)
        assert pytest.approx(BT) == BT_hat


def test_invalid_band_raises():
    with pytest.raises(ValueError):
        BT2radiance(230.0, 3)
    with pytest.raises(ValueError):
        radiance2BT(100.0, 12)
