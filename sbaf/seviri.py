"""
Functions to work with MSG4 SEVIRI data
"""
import numpy as np

# From satpy.readers.seviri_base
C1 = 1.19104273e-5
C2 = 1.43877523

MSG4_PLANCK_COEFFS = {4: {"VC": 2555.280,
                     "ALPHA": 0.9916,
                     "BETA": 2.9438},
          5: {"VC": 1596.080,
                     "ALPHA": 0.9959,
                     "BETA": 2.0780},
          6: {"VC": 1361.748,
                     "ALPHA": 0.9990,
                     "BETA": 0.4929},
           7: {"VC": 1147.433,
                     "ALPHA": 0.9996,
                     "BETA": 0.1731},
           8: {"VC": 1034.851,
                     "ALPHA": 0.9998,
                     "BETA": 0.0597},
            9: {"VC": 931.122,
                     "ALPHA": 0.9983,
                     "BETA": 0.6256},
            10: {"VC": 839.113,
                     "ALPHA": 0.9988,
                     "BETA": 0.4002},
            11: {"VC": 748.585,
                     "ALPHA": 0.9981,
                     "BETA": 0.5635}}


def _get_coeffs(band_id):
    if band_id not in MSG4_PLANCK_COEFFS:
        raise ValueError((f"`band_id` must be an integer between"
                          f" {min(MSG4_PLANCK_COEFFS)} and {max(MSG4_PLANCK_COEFFS)}"))
    coeffs = MSG4_PLANCK_COEFFS[band_id]
    return coeffs["VC"], coeffs["ALPHA"], coeffs["BETA"]


def radiance2BT(radiance, band_id):
    """
    Convert radiance to brightness temperature for the MSG4 SEVIRI
    infrared bands.

    Parameters
    ----------
    radiance : float
        Effective radiance, mW/(m2·sr·cm-1)
    band_id : int
        MSG4 SEVIRI band number (4 - 11)

    Returns
    -------
    BT : float
        Brightness temperature, K
    """
    wavenumber, alpha, beta = _get_coeffs(band_id)
    return (((C2 * wavenumber) /
                np.log((1.0 / radiance) * C1 * wavenumber ** 3 + 1.0)) - beta) / alpha


def BT2radiance(BT, band_id):
    """
    Convert brightness temperature to radiance for the MSG4 SEVIRI
    infrared bands.

    Parameters
    ----------
    BT : float
        Brightness temperature, Kelvin
    band_id : int
        MSG4 SEVIRI band number (4 - 11)

    Returns
    -------
    radiance : float
        Effective radiance, mW/(m2·sr·cm-1)
    """
    wavenumber, alpha, beta = _get_coeffs(band_id)
    radiance = C1 * wavenumber ** 3 / (np.exp(C2 * wavenumber / (alpha * BT + beta)) - 1)
    return radiance
