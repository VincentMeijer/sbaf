"""
Functions to work with MTG1 FCI data
"""
import numpy as np

# Planck constants as used in the operational FCI L1C files
# (radiance_to_bt_conversion_constant_c1/c2 netCDF attributes),
# for radiances in mW/(m2·sr·cm-1)
C1 = 1.1910429748240858e-05
C2 = 1.4387749433517456

# Operational radiance-to-BT conversion coefficients extracted from the
# MTG FCI L1C file attributes (radiance_to_bt_conversion_coefficient_
# wavenumber/a/b) of the 2025-07-11T07:00 repeat cycle — the same values
# satpy uses when reading FCI L1C data (PUG conversion). Channel numbers
# follow the RTTOV/registry convention:
# 10 = WV6.3, 11 = WV7.3, 12 = IR8.7, 13 = IR9.7, 14 = IR10.5,
# 15 = IR12.3, 16 = IR13.3.
MTG1_PLANCK_COEFFS = {10: {"VC": 1603.5819091796875,
                     "ALPHA": 0.993518590927124,
                     "BETA": 3.4607369899749756},
          11: {"VC": 1349.646484375,
                     "ALPHA": 0.9991138577461243,
                     "BETA": 0.4422863721847534},
          12: {"VC": 1143.9576416015625,
                     "ALPHA": 0.9995022416114807,
                     "BETA": 0.2201579511165619},
          13: {"VC": 1035.3956298828125,
                     "ALPHA": 0.9997828006744385,
                     "BETA": 0.08755578100681305},
          14: {"VC": 949.9734497070312,
                     "ALPHA": 0.999032199382782,
                     "BETA": 0.36442750692367554},
          15: {"VC": 813.1241455078125,
                     "ALPHA": 0.9995448589324951,
                     "BETA": 0.14765778183937073},
          16: {"VC": 753.2736206054688,
                     "ALPHA": 0.9994872808456421,
                     "BETA": 0.15411429107189178}}


def _get_coeffs(band_id):
    if band_id not in MTG1_PLANCK_COEFFS:
        raise ValueError((f"`band_id` must be an integer between"
                          f" {min(MTG1_PLANCK_COEFFS)} and {max(MTG1_PLANCK_COEFFS)}"))
    coeffs = MTG1_PLANCK_COEFFS[band_id]
    return coeffs["VC"], coeffs["ALPHA"], coeffs["BETA"]


def radiance2BT(radiance, band_id):
    """
    Convert radiance to brightness temperature for the MTG1 FCI
    infrared bands.

    Parameters
    ----------
    radiance : float
        Effective radiance, mW/(m2·sr·cm-1)
    band_id : int
        MTG1 FCI band number (10 - 16)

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
    Convert brightness temperature to radiance for the MTG1 FCI
    infrared bands.

    Parameters
    ----------
    BT : float
        Brightness temperature, Kelvin
    band_id : int
        MTG1 FCI band number (10 - 16)

    Returns
    -------
    radiance : float
        Effective radiance, mW/(m2·sr·cm-1)
    """
    wavenumber, alpha, beta = _get_coeffs(band_id)
    radiance = C1 * wavenumber ** 3 / (np.exp(C2 * wavenumber / (alpha * BT + beta)) - 1)
    return radiance
