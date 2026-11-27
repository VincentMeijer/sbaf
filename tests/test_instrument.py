import os
import pytest
from sbaf.registry import SRFNotFoundError, get_data_dir, SENSORS
from sbaf.instrument import Instrument


def _create_fake_srf_file(path):
    """Write a minimal 2-column SRF file (wavenumber, response)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("900.0 0.1\n")
        f.write("950.0 0.5\n")
        f.write("1000.0 1.0\n")
        f.write("1050.0 0.5\n")
        f.write("1100.0 0.1\n")


@pytest.fixture
def fake_seviri(tmp_path, monkeypatch):
    """Set up fake MSG4_SEVIRI SRF files in a temp directory."""
    monkeypatch.setenv("SBAF_DATA_DIR", str(tmp_path))
    info = SENSORS["MSG4_SEVIRI"]
    for ch in info["channels"]:
        filename = info["file_pattern"].format(channel=ch)
        filepath = tmp_path / "MSG4_SEVIRI" / filename
        _create_fake_srf_file(str(filepath))
    return tmp_path


def test_instrument_loads_all_channels(fake_seviri):
    inst = Instrument("MSG4_SEVIRI")
    assert len(inst) == len(SENSORS["MSG4_SEVIRI"]["channels"])


def test_instrument_getitem(fake_seviri):
    inst = Instrument("MSG4_SEVIRI")
    srf = inst[5]
    assert srf.channel_number == 5


def test_instrument_getitem_invalid_channel(fake_seviri):
    inst = Instrument("MSG4_SEVIRI")
    with pytest.raises(KeyError):
        inst[99]


def test_instrument_iter(fake_seviri):
    inst = Instrument("MSG4_SEVIRI")
    channels = [srf.channel_number for srf in inst]
    assert channels == sorted(channels)
    assert len(channels) == len(SENSORS["MSG4_SEVIRI"]["channels"])


def test_instrument_channels_property(fake_seviri):
    inst = Instrument("MSG4_SEVIRI")
    assert inst.channels == SENSORS["MSG4_SEVIRI"]["channels"]


def test_instrument_repr(fake_seviri):
    inst = Instrument("MSG4_SEVIRI")
    r = repr(inst)
    assert "MSG4_SEVIRI" in r


def test_instrument_raises_on_missing_data(tmp_path, monkeypatch):
    monkeypatch.setenv("SBAF_DATA_DIR", str(tmp_path))
    with pytest.raises(SRFNotFoundError):
        Instrument("GOES16_ABI")


def test_instrument_raises_on_unknown_sensor():
    with pytest.raises(ValueError, match="Unknown sensor"):
        Instrument("FAKE_SENSOR")
