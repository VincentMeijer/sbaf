import pytest

from sbaf.abi import (radiance2BT, BT2radiance, GOES_ABI_N_VIS_BANDS,
                    GOES_ABI_N_BANDS)


def test_radiance_BT_conversion():
    # Assert identity map for all IR bands (7 - 16)
    for band_id in range(GOES_ABI_N_VIS_BANDS + 1, GOES_ABI_N_BANDS + 1):
        BT = 230.0
        BT_hat = radiance2BT(BT2radiance(BT, band_id), band_id)
        assert pytest.approx(BT) == BT_hat


def test_invalid_band_raises():
    with pytest.raises(ValueError):
        BT2radiance(230.0, GOES_ABI_N_VIS_BANDS)
    with pytest.raises(ValueError):
        radiance2BT(100.0, GOES_ABI_N_BANDS + 1)
