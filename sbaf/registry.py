"""Sensor registry, data directory management, and SRF download."""

import hashlib
import os
import sys
import tarfile
import tempfile
import urllib.request
import zipfile


# "sha256" is the checksum of the upstream archive as used to build the
# published IASI dataset and SBAFs in data/sbaf/. download() refuses an
# archive that no longer matches, so upstream SRF revisions cannot silently
# change reproduced results.
SENSORS = {
    "GOES16_ABI": {
        "url": "https://ncc.nesdis.noaa.gov/GOESR/docs/GOES-R_ABI_PFM_SRF_CWG_v3.zip",
        "sha256": "a0f762598455d03dceb8cb523115b9938d275b6fa53060f70effded565d5a4af",
        "archive_type": "zip",
        "file_pattern": "GOES-R_ABI_PFM_SRF_CWG_ch{channel}.txt",
        "channels": list(range(8, 17)),
    },
    "HIMAWARI_9": {
        "url": "https://nwp-saf.eumetsat.int/downloads/rtcoef_info/visir_srf/rtcoef_himawari_9_ahi_srf/rtcoef_himawari_9_ahi_srf.tar.gz",
        "sha256": "823e7206080acd1d4c7c400fac42efc20243a1ce3e5f59fba65ada60ab4e64be",
        "archive_type": "tar.gz",
        "file_pattern": "rtcoef_himawari_9_ahi_srf_ch{channel:02d}.txt",
        "channels": list(range(7, 17)),
    },
    "MSG4_SEVIRI": {
        "url": "https://nwp-saf.eumetsat.int/downloads/rtcoef_info/visir_srf/rtcoef_msg_4_seviri_srf/rtcoef_msg_4_seviri_srf.tar.gz",
        "sha256": "7cb8e55e790a6a51d39708e5a4933763af2d93c7ef54e9c90a3c218f6e541504",
        "archive_type": "tar.gz",
        "file_pattern": "rtcoef_msg_4_seviri_srf_ch{channel:02d}.txt",
        "channels": list(range(5, 12)),
    },
    "MTG1_FCI": {
        "url": "https://nwp-saf.eumetsat.int/downloads/rtcoef_info/visir_srf/rtcoef_mtg_1_fci_srf/rtcoef_mtg_1_fci_srf.tar.gz",
        "sha256": "63adba2eda978dadb4b323e3b7871045faffa53cc6f731def2df8b5899e65811",
        "archive_type": "tar.gz",
        "file_pattern": "rtcoef_mtg_1_fci_srf_ch{channel:02d}.txt",
        "channels": list(range(10, 17)),
    },
}


class SRFNotFoundError(FileNotFoundError):
    """Raised when SRF data hasn't been downloaded yet."""

    def __init__(self, sensor_name):
        super().__init__(
            f"No SRF data found for '{sensor_name}'. "
            f"Run sbaf.download('{sensor_name}') to fetch it."
        )


def get_data_dir():
    """Return the directory where SRF data is cached.

    Returns
    -------
    str
        Path to the SRF data directory. Uses ``SBAF_DATA_DIR`` environment
        variable if set, otherwise ``~/.cache/sbaf/srf/``.
    """
    env = os.environ.get("SBAF_DATA_DIR")
    if env:
        return env
    return os.path.join(os.path.expanduser("~"), ".cache", "sbaf", "srf")


def get_srf_path(sensor_name, channel):
    """Return the expected file path for a sensor's channel SRF.

    Parameters
    ----------
    sensor_name : str
        Sensor name, must be a key in ``SENSORS``.
    channel : int
        Channel number.

    Returns
    -------
    str
        Full path to the SRF file.

    Raises
    ------
    ValueError
        If sensor_name is not in the registry or channel is invalid.
    """
    if sensor_name not in SENSORS:
        raise ValueError(
            f"Unknown sensor '{sensor_name}'. "
            f"Available: {available_sensors()}"
        )
    info = SENSORS[sensor_name]
    if channel not in info["channels"]:
        raise ValueError(
            f"Channel {channel} not available for '{sensor_name}'. "
            f"Available channels: {info['channels']}"
        )
    filename = info["file_pattern"].format(channel=channel)
    return os.path.join(get_data_dir(), sensor_name, filename)


def available_sensors():
    """Return sorted list of sensor names in the registry.

    Returns
    -------
    list of str
        Available sensor names.
    """
    return sorted(SENSORS.keys())


def _sha256(path):
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(sensor_name, verify=True):
    """Download and extract SRF data for a sensor.

    Parameters
    ----------
    sensor_name : str
        Sensor name, must be a key in ``SENSORS``.
    verify : bool, default=True
        Check the archive against the SHA-256 checksum in ``SENSORS``.
        Set to False to accept an upstream archive that has changed since
        the published SBAFs were made (results may then differ).

    Raises
    ------
    ValueError
        If sensor_name is not in the registry, or if ``verify`` is True
        and the downloaded archive does not match the recorded checksum.
    """
    if sensor_name not in SENSORS:
        raise ValueError(
            f"Unknown sensor '{sensor_name}'. "
            f"Available: {available_sensors()}"
        )
    info = SENSORS[sensor_name]
    dest_dir = os.path.join(get_data_dir(), sensor_name)
    os.makedirs(dest_dir, exist_ok=True)

    url = info["url"]
    archive_type = info["archive_type"]

    suffix = ".zip" if archive_type == "zip" else ".tar.gz"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp_path = tmp.name

    try:
        print(f"Downloading SRF data for {sensor_name}...")
        urllib.request.urlretrieve(url, tmp_path)

        if verify:
            actual = _sha256(tmp_path)
            if actual != info["sha256"]:
                raise ValueError(
                    f"SRF archive for '{sensor_name}' from {url} has SHA-256 "
                    f"{actual}, expected {info['sha256']}. The upstream file "
                    "has changed since the published SBAFs were made. Use "
                    "download(..., verify=False) to accept it anyway."
                )

        if archive_type == "zip":
            with zipfile.ZipFile(tmp_path, "r") as zf:
                zf.extractall(dest_dir)
        else:
            with tarfile.open(tmp_path, "r:gz") as tf:
                if sys.version_info >= (3, 12):
                    tf.extractall(dest_dir, filter='data')
                else:
                    tf.extractall(dest_dir)

        print(f"SRF data for {sensor_name} saved to {dest_dir}")
    finally:
        os.unlink(tmp_path)
