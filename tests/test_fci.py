import pytest

from sbaf.fci import radiance2BT, BT2radiance, MTG1_PLANCK_COEFFS


def test_radiance_BT_conversion():
    # Assert identity map for all IR bands (10 - 16)
    for band_id in MTG1_PLANCK_COEFFS:
        BT = 230.0
        BT_hat = radiance2BT(BT2radiance(BT, band_id), band_id)
        assert pytest.approx(BT) == BT_hat


def test_invalid_band_raises():
    with pytest.raises(ValueError):
        BT2radiance(230.0, 9)
    with pytest.raises(ValueError):
        radiance2BT(100.0, 17)
