"""
Implement the SpectralResponseFunction class that can be used to 
read in and store spectral response functions from a file, as well as visualize
them.
"""
import os
import re

import numpy as np
from scipy.interpolate import interp1d
from scipy.integrate import simpson


class SpectralResponseFunction:

    def __init__(self, filename_or_sensor, channel=None):
        """Create a SpectralResponseFunction.

        Parameters
        ----------
        filename_or_sensor : str
            Either a file path to an SRF data file, or a sensor name
            from the registry (e.g. ``"MSG4_SEVIRI"``).
        channel : int, optional
            Channel number. Required when *filename_or_sensor* is a
            sensor name; must be omitted for direct file paths.

        Raises
        ------
        ValueError
            If sensor name is unknown or channel is invalid.
        SRFNotFoundError
            If SRF data has not been downloaded for the sensor.
        """
        # Lazy initialization
        self._central_wavelength = None
        self._channel_number = None
        self._wavelength_interval = None

        if channel is not None:
            # Sensor + channel mode
            from sbaf.registry import get_srf_path, SRFNotFoundError
            self.filename = get_srf_path(filename_or_sensor, channel)
            if not os.path.isfile(self.filename):
                raise SRFNotFoundError(filename_or_sensor)
        else:
            # Direct filename mode
            self.filename = filename_or_sensor

        self.read_srf_file()
    
    def __repr__(self):
        basename = os.path.basename(self.filename)
        return (f'SpectralResponseFunction(filename="{basename}"'
                f', central_wavelength={self.central_wavelength:.2f} um)')
    
    @property
    def channel_number(self):
        if self._channel_number is None:
            basename = os.path.basename(self.filename)
            match = re.search(r"ch(\d{1,2})", basename)
            if match is None:
                raise ValueError(
                    f"Cannot determine channel number from filename '{basename}':"
                    " expected a 'ch<number>' pattern"
                )
            self._channel_number = int(match.group(1))
        return self._channel_number

    @property
    def wavelength_interval(self):
        """Wavelength bounds of the significant part of the SRF.

        The interval spans all tabulated wavelengths where the response
        exceeds 5 % of the actual peak response, i.e.
        ``response > 0.05 * response.max()``. For SRFs normalized to a
        peak of one this equals an absolute threshold of 0.05.

        Returns
        -------
        list of float
            ``[lower, upper]`` in micrometres, with ``lower <= upper``
            regardless of the order in which the wavelengths are stored
            (they are stored in decreasing order).
        """
        if self._wavelength_interval is None:
            mask = self.response > 0.05 * np.max(self.response)
            selected = self.wavelengths[mask]
            self._wavelength_interval = [float(np.min(selected)),
                                         float(np.max(selected))]
        return self._wavelength_interval

    def read_srf_file(self):
        
        wavenumbers = []
        response = []
        goes_file = False
        with open(self.filename) as f:
            for line in f:
                stripped = line.strip()
                if not stripped or not stripped[0].isdigit():
                    continue
                entries = stripped.split()

                if len(entries) not in [2, 3]:
                    continue

                # GOES-16 ABI file
                if len(entries) == 3:
                    wavenumbers.append(float(entries[1]))
                    response.append(float(entries[2]))
                    goes_file = True

                # rtcoef file
                else:
                    wavenumbers.append(float(entries[0]))
                    response.append(float(entries[1]))

        # Convert to numpy arrays
        self.wavenumbers = np.array(wavenumbers)
        self.response = np.array(response)

        # Account for ordering by wavelength for GOES SRF files
        if goes_file:
            self.wavenumbers = self.wavenumbers[::-1]
            self.response = self.response[::-1]
        
        # 1e4 to convert from cm to microns
        self.wavelengths = 1e4 / self.wavenumbers

        # Create interpolating cubic spline
        self._spline = interp1d(self.wavenumbers, self.response, kind='cubic',
                                fill_value=0.0, bounds_error=False)
        


    def plot(self, ax=None, wavenumber=False, **kwargs):
        import matplotlib.pyplot as plt

        if wavenumber:
            x = self.wavenumbers
            y = self.response
            xlabel = r"Wavenumber, cm${}^{-1}$"
        else:
            # Reverse order since wavelengths are stored in decreasing order
            x = self.wavelengths[::-1]
            y = self.response[::-1]
            xlabel = r"Wavelength, $\mu$m"

        if ax is not None:
            ax.plot(x, y, **kwargs)
        else:
            fig, ax = plt.subplots(dpi=300)
            ax.plot(x, y, **kwargs)
            ax.set(xlabel=xlabel, ylabel="Spectral response")
            return fig, ax

    def _compute_central_wavelength(self):
        return np.sum(self.wavelengths * self.response) / np.sum(self.response)
    
    @property
    def central_wavelength(self):
        if self._central_wavelength is None:
            self._central_wavelength = self._compute_central_wavelength()
        return self._central_wavelength
    
    def __call__(self, wavelength=None, wavenumber=None):
        """
        Evaluates the spectral response function at the given wavelength or
        wavenumber

        Parameters
        ----------
        wavelength : float
            Wavelength in micrometer
        wavenumber : float
            Wavenumber in cm-1

        Returns
        -------
        float
            The response of the SRF at the given input
        """
        if wavelength is None and wavenumber is None:
            raise ValueError("Either wavelength or wavenumber must be given")
        elif wavelength is None:
            xq = wavenumber
        else:
            # 1e4 to convert from 1/micron to 1/cm
            xq = 1e4 / wavelength
        
        return self._spline(xq)

        
    def get_response(self, inputs, wavelengths=None, wavenumbers=None):
        """
        Compute the SRF-weighted band average of a spectrum.

        The band average is taken in wavenumber space,

            response = integral(inputs(nu) * srf(nu) dnu)
                       / integral(srf(nu) dnu),

        where nu is wavenumber in cm-1 and srf is the SRF, interpolated
        to the input sample locations with a cubic spline. Both integrals
        use Simpson's rule over the input samples. The operation is linear in `inputs`: the
        return value is a band-averaged *input quantity*, in the same units
        as `inputs`, and not a brightness temperature.

        To obtain a physical synthetic channel radiance, `inputs` must be
        spectral radiance per unit wavenumber, e.g. mW/(m2 sr cm-1) as
        provided by IASI L1C. The result is then the channel's effective
        radiance in the same units, which is what the sensor-specific
        ``radiance2BT`` functions (:func:`sbaf.abi.radiance2BT`,
        :func:`sbaf.seviri.radiance2BT`, :func:`sbaf.fci.radiance2BT`)
        expect. Spectral radiance per unit wavelength must first be
        converted to per unit wavenumber by the caller.

        Do not pass spectral brightness temperatures to obtain a channel
        brightness temperature. Because the Planck function is nonlinear,
        the band average of spectral brightness temperatures is generally
        not equal to the brightness temperature of the band-averaged
        radiance. Convolve radiances first, then convert the result with
        the sensor's ``radiance2BT``.

        Parameters
        ----------
        inputs : np.ndarray
            Spectrum sampled at `wavenumbers` (or `wavelengths`). For a
            synthetic channel radiance, use spectral radiance per unit
            wavenumber. If multi-dimensional, the last axis is the
            spectral axis.
        wavelengths : np.ndarray, optional
            Sample locations of `inputs` in micrometer. They are converted
            to wavenumber (``1e4 / wavelengths``) and the integration is
            still done in wavenumber. This only changes how the sample
            locations are given; it does not convert per-wavelength
            spectral radiance into per-wavenumber spectral radiance.
        wavenumbers : np.ndarray, optional
            Sample locations of `inputs` in cm-1. Used if `wavelengths`
            is not given.

        Returns
        -------
        response : float or np.ndarray
            SRF-weighted band average of `inputs`, in the same units as
            `inputs`. It has the shape of `inputs` without the last axis.

        Raises
        ------
        ValueError
            If neither `wavelengths` nor `wavenumbers` is given.

        Examples
        --------
        Synthetic GOES-16 ABI channel 14 brightness temperature from IASI
        spectral radiances in mW/(m2 sr cm-1):

        >>> from sbaf import SpectralResponseFunction, abi
        >>> srf = SpectralResponseFunction("GOES16_ABI", channel=14)  # doctest: +SKIP
        >>> radiance = srf.get_response(radiances, wavenumbers=wavenumbers)  # doctest: +SKIP
        >>> bt = abi.radiance2BT(radiance, 14)  # doctest: +SKIP
        """
        if wavelengths is None and wavenumbers is None:
            raise ValueError("Either wavelengths or wavenumbers must be given")
        elif wavelengths is None:
            x = wavenumbers
        else:
            # Reverse the spectral (last) axis if given as function of
            # wavelength, so that wavenumbers are increasing
            x = 1e4 / wavelengths[::-1]
            inputs = inputs[..., ::-1]

        srf = self(wavenumber=x)
        numerator = simpson(inputs * srf, x=x, axis=-1)
        denominator = simpson(srf, x=x, axis=-1)
        response = numerator / denominator
        return response