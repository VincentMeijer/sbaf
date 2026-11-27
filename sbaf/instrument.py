"""Instrument class — a collection of SRFs for a satellite sensor."""

import os

from sbaf.registry import SENSORS, SRFNotFoundError, get_data_dir, get_srf_path
from sbaf.srf import SpectralResponseFunction


class Instrument:
    """Collection of SpectralResponseFunctions for a satellite sensor.

    Parameters
    ----------
    name : str
        Sensor name, e.g. ``"GOES16_ABI"``. Must be a key in the sensor
        registry.

    Raises
    ------
    ValueError
        If *name* is not in the sensor registry.
    SRFNotFoundError
        If SRF data for the sensor has not been downloaded.

    Examples
    --------
    >>> from sbaf import Instrument, download
    >>> download("MSG4_SEVIRI")
    >>> seviri = Instrument("MSG4_SEVIRI")
    >>> srf_ch9 = seviri[9]
    >>> for srf in seviri:
    ...     print(srf)
    """

    def __init__(self, name):
        if name not in SENSORS:
            raise ValueError(
                f"Unknown sensor '{name}'. "
                f"Available: {sorted(SENSORS.keys())}"
            )
        self.name = name
        info = SENSORS[name]
        sensor_dir = os.path.join(get_data_dir(), name)

        if not os.path.isdir(sensor_dir):
            raise SRFNotFoundError(name)

        self._srfs = {}
        for ch in info["channels"]:
            path = get_srf_path(name, ch)
            if not os.path.isfile(path):
                raise SRFNotFoundError(name)
            self._srfs[ch] = SpectralResponseFunction(path)

    def __getitem__(self, channel):
        return self._srfs[channel]

    def __iter__(self):
        for ch in sorted(self._srfs):
            yield self._srfs[ch]

    def __contains__(self, channel):
        return channel in self._srfs

    def __len__(self):
        return len(self._srfs)

    def __repr__(self):
        return f'Instrument("{self.name}", channels={sorted(self._srfs.keys())})'

    @property
    def channels(self):
        """Sorted list of available channel numbers."""
        return sorted(self._srfs.keys())
