"""
Functions to work with GOES ABI data
"""
from io import StringIO

import numpy as np
import pandas as pd

# Source for data
# Table 8 in ABTD
# https://www.star.nesdis.noaa.gov/goesr/documents/ATBDs/Enterprise/
# ATBD_Enterprise_Cloud_and_Moisture_Imagery_Product_v5_2024-03-18.pdf

data = """
7 3.89 2574.06 203135.00 3703.50 0.44554 0.99938
8 6.17 1620.53 50687.10 2331.58 1.54088 0.99669
9 6.93 1442.62 35759.10 2075.61 0.33955 0.99919
10 7.34 1363.02 30160.00 1961.08 0.05653 0.99986
11 8.44 1182.87 19712.50 1701.89 0.19396 0.99946
12 9.61 1040.54 13418.50 1497.10 0.09143 0.99971
13 10.33 968.97 10835.60 1394.12 0.07786 0.99974
14 11.19 893.48 8495.35 1285.52 0.21781 0.99922
15 12.27 814.68 6439.94 1172.14 0.22019 0.99914
16 13.27 751.93 5063.58 1081.86 0.06224 0.99974
"""
GOES16_PLANCK_COEFFS = pd.read_table(StringIO(data),
                   header=None, names=["band_id", "central_wl_micron",
                            "central_wn_cm-1", "fk1", "fk2", "bc1", "bc2"],
                                sep=" ")
GOES16_PLANCK_COEFFS = GOES16_PLANCK_COEFFS.set_index("band_id")
GOES_ABI_N_BANDS = 16
GOES_ABI_N_IR_BANDS = 10
GOES_ABI_N_VIS_BANDS = GOES_ABI_N_BANDS - GOES_ABI_N_IR_BANDS

def BT2radiance(BT, band_id):
    """
    Convert brightness temperature to radiance for the GOES-16 ABI
    infrared bands.

    Parameters
    ----------
    BT : float
        Brightness temperature, Kelvin
    band_id : int
        GOES ABI band number (7 - 16)
    
    Returns
    -------
    radiance : float
        Effective radiance, mW/(m2·sr·cm-1)
    """

    if band_id <= GOES_ABI_N_VIS_BANDS or band_id > GOES_ABI_N_BANDS:
        raise ValueError((f"`band_id` must be an integer between"
                         f" {GOES_ABI_N_VIS_BANDS + 1} and {GOES_ABI_N_BANDS}"))

    data_row = GOES16_PLANCK_COEFFS.loc[band_id]
    fk1, fk2, bc1, bc2 = data_row[["fk1", "fk2", "bc1", "bc2"]]

    radiance = fk1 / (np.exp(fk2 / (bc1 + (bc2 * BT))) - 1)
    return radiance


def radiance2BT(radiance, band_id):
    """
    Convert radiance to brightness temperature for the GOES-16 ABI
    infrared bands.

    Parameters
    ----------
    radiance : float
        Effective radiance, mW/(m2·sr·cm-1)
    band_id : int
        GOES ABI band number (7 - 16)
    
    Returns
    -------
    BT : float
        Brightness temperature, K
    """
    if band_id <= GOES_ABI_N_VIS_BANDS or band_id > GOES_ABI_N_BANDS:
        raise ValueError((f"`band_id` must be an integer between"
                        f" {GOES_ABI_N_VIS_BANDS + 1} and {GOES_ABI_N_BANDS}"))

    data_row = GOES16_PLANCK_COEFFS.loc[band_id]
    fk1, fk2, bc1, bc2 = data_row[["fk1", "fk2", "bc1", "bc2"]]

    BT = (fk2 / (np.log((fk1 / radiance) + 1)) - bc1) / bc2
    return BT