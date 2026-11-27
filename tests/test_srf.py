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
