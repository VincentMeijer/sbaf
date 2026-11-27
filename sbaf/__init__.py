"""SBAF: Create and apply Spectral Band Adjustment Factors using MetOp IASI data."""

from sbaf.srf import SpectralResponseFunction
from sbaf.instrument import Instrument
from sbaf.sbaf import SBAF
from sbaf.registry import download, available_sensors, SRFNotFoundError

__version__ = "0.1.0"
