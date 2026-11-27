"""Exit-status tests for scripts/download_iasi.py (issue #4).

eumdac and the credential loader are replaced with fakes, so these tests
need neither network access nor EUMETSAT credentials.
"""
import io
import os
import sys
import types

import pytest

click = pytest.importorskip("click")
from click.testing import CliRunner

# Stub eumdac so the script imports without the optional dependency.
sys.modules.setdefault("eumdac", types.ModuleType("eumdac"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import download_iasi

SECRET = "super-secret-value"


class FakeProduct:
    """Minimal stand-in for an eumdac product."""

    def __init__(self, product_id, fail=False):
        self.product_id = product_id
        self.fail = fail

    def __str__(self):
        return self.product_id

    def open(self):
        if self.fail:
            raise RuntimeError("simulated network error")
        stream = io.BytesIO(b"payload")
        stream.name = self.product_id + ".zip"
        return stream


class FailMidway(io.RawIOBase):
    """Readable stream that fails after the .part file has been created."""

    def __init__(self, name):
        self.name = name

    def readable(self):
        return True

    def readinto(self, b):
        raise RuntimeError("simulated interrupted transfer")


@pytest.fixture
def fake_eumdac(monkeypatch):
    """Patch eumdac/credentials; return the set of IDs that should fail."""
    failing = set()

    class FakeDataStore:
        def __init__(self, token):
            pass

        def get_product(self, collection_id, product_id):
            return FakeProduct(product_id, fail=product_id in failing)

    monkeypatch.setattr(download_iasi, "load_credentials", lambda: ("key", SECRET))
    monkeypatch.setattr(download_iasi.eumdac, "AccessToken", lambda creds: object(), raising=False)
    monkeypatch.setattr(download_iasi.eumdac, "DataStore", FakeDataStore, raising=False)
    return failing


def write_list(tmp_path, ids):
    path = tmp_path / "products.txt"
    path.write_text("\n".join(ids) + "\n")
    return str(path)


def test_failed_product_gives_nonzero_exit(tmp_path, fake_eumdac):
    fake_eumdac.add("BAD_PRODUCT")
    product_list = write_list(tmp_path, ["GOOD_PRODUCT", "BAD_PRODUCT"])
    out_dir = tmp_path / "out"

    result = CliRunner().invoke(
        download_iasi.main, [str(out_dir), "--product-list", product_list]
    )

    assert result.exit_code != 0
    assert "BAD_PRODUCT" in result.output
    assert "1 product(s) failed" in result.output
    assert SECRET not in result.output
    assert (out_dir / "GOOD_PRODUCT.zip").exists()
    assert not list(out_dir.glob("*.part"))


def test_all_successful_exits_zero(tmp_path, fake_eumdac):
    product_list = write_list(tmp_path, ["A", "B"])
    out_dir = tmp_path / "out"

    result = CliRunner().invoke(
        download_iasi.main, [str(out_dir), "--product-list", product_list]
    )

    assert result.exit_code == 0, result.output
    assert (out_dir / "A.zip").exists()
    assert (out_dir / "B.zip").exists()


def test_already_downloaded_exits_zero(tmp_path, fake_eumdac):
    # Even a product that would fail is fine if it is already present.
    fake_eumdac.update({"ZIPPED", "UNZIPPED"})
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "ZIPPED.zip").write_bytes(b"x")
    (out_dir / "UNZIPPED").mkdir()
    (out_dir / "UNZIPPED" / "file.nat").write_bytes(b"x")
    product_list = write_list(tmp_path, ["ZIPPED", "UNZIPPED"])

    result = CliRunner().invoke(
        download_iasi.main, [str(out_dir), "--product-list", product_list]
    )

    assert result.exit_code == 0, result.output


def test_partial_file_removed_on_failure(tmp_path):
    class MidwayProduct(FakeProduct):
        def open(self):
            return FailMidway(self.product_id + ".zip")

    download_dir = os.path.join(str(tmp_path), "")
    ok = download_iasi.download_product(MidwayProduct("MID"), download_dir)

    assert ok is False
    assert not os.path.exists(download_dir + "MID.zip.part")
    assert not os.path.exists(download_dir + "MID.zip")
