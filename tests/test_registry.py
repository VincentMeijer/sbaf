# tests/test_registry.py
import os
import pytest
from sbaf.registry import (
    SENSORS, get_data_dir, get_srf_path, available_sensors, SRFNotFoundError
)


def test_available_sensors_returns_sorted_list():
    result = available_sensors()
    assert isinstance(result, list)
    assert result == sorted(result)
    assert "GOES16_ABI" in result
    assert "MSG4_SEVIRI" in result
    assert "MTG1_FCI" in result
    assert "HIMAWARI_9" in result


def test_sensors_registry_has_required_keys():
    for name, info in SENSORS.items():
        assert "url" in info
        assert "archive_type" in info
        assert "file_pattern" in info
        assert "channels" in info
        assert len(info["sha256"]) == 64
        assert info["archive_type"] in ("zip", "tar.gz")


def test_get_data_dir_default(tmp_path, monkeypatch):
    monkeypatch.delenv("SBAF_DATA_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    result = get_data_dir()
    assert result == os.path.join(str(tmp_path), ".cache", "sbaf", "srf")


def test_get_data_dir_from_env(tmp_path, monkeypatch):
    custom = str(tmp_path / "custom_srf")
    monkeypatch.setenv("SBAF_DATA_DIR", custom)
    result = get_data_dir()
    assert result == custom


def test_get_srf_path_valid(tmp_path, monkeypatch):
    custom = str(tmp_path / "srf_data")
    monkeypatch.setenv("SBAF_DATA_DIR", custom)
    result = get_srf_path("GOES16_ABI", 8)
    expected = os.path.join(custom, "GOES16_ABI", "GOES-R_ABI_PFM_SRF_CWG_ch8.txt")
    assert result == expected


def test_get_srf_path_unknown_sensor():
    with pytest.raises(ValueError, match="Unknown sensor"):
        get_srf_path("FAKE_SENSOR", 1)


def test_get_srf_path_invalid_channel():
    with pytest.raises(ValueError, match="Channel"):
        get_srf_path("GOES16_ABI", 999)


def test_srf_not_found_error():
    err = SRFNotFoundError("GOES16_ABI")
    assert "GOES16_ABI" in str(err)
    assert "sbaf.download" in str(err)
    assert isinstance(err, FileNotFoundError)


def test_download_rejects_changed_archive(tmp_path, monkeypatch):
    import sbaf.registry as registry

    monkeypatch.setenv("SBAF_DATA_DIR", str(tmp_path))

    def fake_urlretrieve(url, path):
        with open(path, "wb") as f:
            f.write(b"not the archive we pinned")

    monkeypatch.setattr(registry.urllib.request, "urlretrieve", fake_urlretrieve)
    with pytest.raises(ValueError, match="SHA-256"):
        registry.download("MSG4_SEVIRI")
