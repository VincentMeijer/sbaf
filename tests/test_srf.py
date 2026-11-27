import os
import pytest
from sbaf.srf import SpectralResponseFunction
from sbaf.registry import SRFNotFoundError, SENSORS


def _create_fake_srf_file(path):
    """Write a minimal 2-column SRF file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("900.0 0.1\n")
        f.write("950.0 0.5\n")
        f.write("1000.0 1.0\n")
        f.write("1050.0 0.5\n")
        f.write("1100.0 0.1\n")


def test_srf_from_sensor_and_channel(tmp_path, monkeypatch):
    monkeypatch.setenv("SBAF_DATA_DIR", str(tmp_path))
    info = SENSORS["MSG4_SEVIRI"]
    filename = info["file_pattern"].format(channel=9)
    filepath = tmp_path / "MSG4_SEVIRI" / filename
    _create_fake_srf_file(str(filepath))

    srf = SpectralResponseFunction("MSG4_SEVIRI", channel=9)
    assert srf.channel_number == 9
    assert len(srf.wavenumbers) == 5


def test_srf_from_filename(tmp_path):
    filepath = tmp_path / "custom_srf_ch03.txt"
    _create_fake_srf_file(str(filepath))

    srf = SpectralResponseFunction(str(filepath))
    assert len(srf.wavenumbers) == 5


def test_srf_sensor_mode_raises_when_not_downloaded(tmp_path, monkeypatch):
    monkeypatch.setenv("SBAF_DATA_DIR", str(tmp_path))
    with pytest.raises(SRFNotFoundError):
        SpectralResponseFunction("GOES16_ABI", channel=14)


def test_srf_sensor_mode_invalid_channel(tmp_path, monkeypatch):
    monkeypatch.setenv("SBAF_DATA_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="Channel"):
        SpectralResponseFunction("MSG4_SEVIRI", channel=99)


def test_srf_sensor_mode_invalid_sensor():
    with pytest.raises(ValueError, match="Unknown sensor"):
        SpectralResponseFunction("FAKE_SENSOR", channel=1)


def test_srf_file_with_blank_lines(tmp_path):
    """Blank lines and header text in SRF files must be skipped, not crash."""
    filepath = tmp_path / "srf_with_blanks_ch05.txt"
    with open(filepath, "w") as f:
        f.write("Header line\n")
        f.write("\n")
        f.write("900.0 0.1\n")
        f.write("950.0 0.5\n")
        f.write("1000.0 1.0\n")
        f.write("\n")
        f.write("1050.0 0.5\n")
        f.write("1100.0 0.1\n")

    srf = SpectralResponseFunction(str(filepath))
    assert len(srf.wavenumbers) == 5
    assert srf.channel_number == 5


def test_channel_number_missing_pattern(tmp_path):
    """A filename without a 'chNN' pattern should raise a clear error."""
    filepath = tmp_path / "no_channel_here.txt"
    _create_fake_srf_file(str(filepath))
    srf = SpectralResponseFunction(str(filepath))
    with pytest.raises(ValueError, match="channel number"):
        srf.channel_number


def test_get_response_multidimensional_wavelengths(tmp_path):
    """get_response must reverse the spectral (last) axis for wavelength
    input, leaving the batch axis untouched."""
    import numpy as np

    filepath = tmp_path / "srf_ch01.txt"
    _create_fake_srf_file(str(filepath))
    srf = SpectralResponseFunction(str(filepath))

    wavenumbers = np.linspace(900.0, 1100.0, 21)
    wavelengths = (1e4 / wavenumbers)[::-1]  # increasing wavelength

    inputs = np.vstack([np.full(21, 10.0), np.full(21, 20.0)])

    # Constant spectra: band response equals the constant, per batch element
    response_wn = srf.get_response(inputs, wavenumbers=wavenumbers)
    response_wl = srf.get_response(inputs, wavelengths=wavelengths)
    assert pytest.approx([10.0, 20.0]) == response_wn
    assert pytest.approx([10.0, 20.0]) == response_wl


def test_wavelength_interval_increasing_order(tmp_path):
    """Bounds are [lower, upper] although wavelengths are stored decreasing."""
    filepath = tmp_path / "srf_ch07.txt"
    _create_fake_srf_file(str(filepath))
    srf = SpectralResponseFunction(str(filepath))
    # Storage order used by the real sensor files: decreasing wavelength
    assert srf.wavelengths[0] > srf.wavelengths[-1]

    lower, upper = srf.wavelength_interval
    assert lower <= upper
    assert lower == pytest.approx(1e4 / 1100.0)
    assert upper == pytest.approx(1e4 / 900.0)


def test_wavelength_interval_goes_format_relative_threshold(tmp_path):
    """GOES 3-column files are reversed on read; threshold is 5 % of peak."""
    filepath = tmp_path / "goes_srf_ch14.txt"
    # Columns: wavelength (um), wavenumber (cm-1), response; increasing
    # wavelength, peak response 0.5 (not normalized to one)
    rows = [(1e4 / wn, wn, r) for wn, r in
            [(1100.0, 0.02), (1050.0, 0.1), (1000.0, 0.5),
             (950.0, 0.1), (900.0, 0.02)]]
    with open(filepath, "w") as f:
        for wl, wn, r in rows:
            f.write(f"{wl} {wn} {r}\n")
    srf = SpectralResponseFunction(str(filepath))
    assert srf.wavelengths[0] > srf.wavelengths[-1]

    lower, upper = srf.wavelength_interval
    # 0.02 < 0.05 * 0.5 = 0.025 is excluded; 0.1 is included
    assert lower == pytest.approx(1e4 / 1050.0)
    assert upper == pytest.approx(1e4 / 950.0)

# Planck radiation constants for radiance in mW/(m2 sr cm-1) and wavenumber
# in cm-1 (same values as sbaf.seviri)
_C1 = 1.19104273e-5
_C2 = 1.43877523


def _planck_wavenumber(wavenumber, temperature):
    """Spectral radiance per unit wavenumber, mW/(m2 sr cm-1)."""
    import numpy as np

    return _C1 * wavenumber**3 / (np.exp(_C2 * wavenumber / temperature) - 1.0)


def _planck_wavenumber_inverse(wavenumber, radiance):
    """Brightness temperature of a radiance at a single wavenumber, K."""
    import numpy as np

    return _C2 * wavenumber / np.log(_C1 * wavenumber**3 / radiance + 1.0)


def test_get_response_is_wavenumber_weighted_band_average(tmp_path):
    """get_response returns the SRF-weighted average in wavenumber space,
    in the units of the input (here a blackbody spectral radiance)."""
    import numpy as np

    filepath = tmp_path / "srf_ch01.txt"
    _create_fake_srf_file(str(filepath))
    srf = SpectralResponseFunction(str(filepath))

    wavenumbers = np.linspace(900.0, 1100.0, 2001)
    radiance = _planck_wavenumber(wavenumbers, 280.0)
    from scipy.integrate import trapezoid

    weights = srf(wavenumber=wavenumbers)
    expected = trapezoid(radiance * weights, wavenumbers) / trapezoid(
        weights, wavenumbers
    )

    result = srf.get_response(radiance, wavenumbers=wavenumbers)
    assert result == pytest.approx(expected, rel=1e-6)

    # A blackbody band radiance lies between the Planck radiances at the
    # band edges, so the result is a radiance, not a temperature.
    assert radiance.min() < result < radiance.max()


def test_get_response_wavelengths_do_not_convert_radiance_units(tmp_path):
    """Passing wavelengths only changes how sample locations are given; the
    per-wavenumber radiance is not multiplied by a Jacobian."""
    import numpy as np

    filepath = tmp_path / "srf_ch01.txt"
    _create_fake_srf_file(str(filepath))
    srf = SpectralResponseFunction(str(filepath))

    wavenumbers = np.linspace(900.0, 1100.0, 201)
    radiance = _planck_wavenumber(wavenumbers, 250.0)

    result_wn = srf.get_response(radiance, wavenumbers=wavenumbers)
    result_wl = srf.get_response(
        radiance[::-1], wavelengths=(1e4 / wavenumbers)[::-1]
    )
    assert result_wl == pytest.approx(result_wn, rel=1e-12)


def test_get_response_band_average_of_bt_is_not_channel_bt(tmp_path):
    """Convolving radiance and then converting to BT differs from averaging
    spectral BTs, because the Planck function is nonlinear."""
    import numpy as np

    filepath = tmp_path / "srf_ch01.txt"
    _create_fake_srf_file(str(filepath))
    srf = SpectralResponseFunction(str(filepath))

    wavenumbers = np.linspace(900.0, 1100.0, 2001)
    # Spectrally varying brightness temperature (e.g. an absorption feature)
    spectral_bt = 220.0 + 60.0 * (wavenumbers - 900.0) / 200.0
    radiance = _planck_wavenumber(wavenumbers, spectral_bt)

    band_radiance = srf.get_response(radiance, wavenumbers=wavenumbers)
    channel_bt = _planck_wavenumber_inverse(1000.0, band_radiance)
    mean_bt = srf.get_response(spectral_bt, wavenumbers=wavenumbers)

    assert abs(channel_bt - mean_bt) > 0.1


@pytest.mark.parametrize(
    "sensor, module_name, channel",
    [
        ("GOES16_ABI", "abi", 14),
        ("GOES16_ABI", "abi", 8),
        ("MSG4_SEVIRI", "seviri", 9),
        ("MSG4_SEVIRI", "seviri", 5),
    ],
)
@pytest.mark.parametrize("temperature", [200.0, 250.0, 300.0])
def test_get_response_blackbody_round_trip(sensor, module_name, channel,
                                           temperature):
    """A blackbody spectrum in mW/(m2 sr cm-1), convolved with the real SRF
    and converted with the sensor's radiance2BT, returns its temperature."""
    import importlib

    import numpy as np

    try:
        srf = SpectralResponseFunction(sensor, channel=channel)
    except SRFNotFoundError:
        pytest.skip(f"SRF data for {sensor} not downloaded")
    module = importlib.import_module(f"sbaf.{module_name}")

    wavenumbers = np.arange(645.0, 2760.0, 0.25)  # IASI spectral grid
    radiance = _planck_wavenumber(wavenumbers, temperature)
    band_radiance = srf.get_response(radiance, wavenumbers=wavenumbers)
    bt = module.radiance2BT(band_radiance, channel)
    # Tolerance covers the published band-correction coefficients, which
    # were fit by the agencies on their own spectral grids
    assert bt == pytest.approx(temperature, abs=0.1)
