"""Tests for the atomic FCI chunk download in scripts/download_fci.py."""

import io
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))


_STUBBED = []


def _stub_missing(name, **attrs):
    """Register a stub module for an optional dependency that is absent."""
    try:
        __import__(name)
    except ImportError:
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        sys.modules[name] = mod
        _STUBBED.append(name)


# The download helper needs neither credentials nor the network; stub the
# optional ``download`` extra so the test runs in the default environment.
_stub_missing("eumdac")
_stub_missing("click", command=lambda *a, **k: (lambda f: f),
              argument=lambda *a, **k: (lambda f: f),
              option=lambda *a, **k: (lambda f: f),
              Path=lambda *a, **k: None, ClickException=Exception)

from download_fci import download_entry  # noqa: E402

# Remove the stubs again so they do not leak into other test modules (e.g.
# a fake ``click`` would defeat ``pytest.importorskip("click")`` elsewhere).
for _name in _STUBBED:
    sys.modules.pop(_name, None)

PAYLOAD = b"x" * 10_000


class FailingStream(io.RawIOBase):
    """Stream that returns some bytes and then raises mid-transfer."""

    def __init__(self, data, fail_after):
        self._buf = io.BytesIO(data)
        self._fail_after = fail_after

    def readable(self):
        return True

    def readinto(self, b):
        if self._buf.tell() >= self._fail_after:
            raise ConnectionError("simulated network failure")
        n = min(len(b), self._fail_after - self._buf.tell())
        chunk = self._buf.read(n)
        b[:len(chunk)] = chunk
        return len(chunk)


class FakeProduct:
    """Minimal stand-in for an eumdac product."""

    def __init__(self, fail_after=None):
        self.fail_after = fail_after

    def open(self, entry):
        if self.fail_after is None:
            return io.BytesIO(PAYLOAD)
        return FailingStream(PAYLOAD, self.fail_after)


def test_interrupted_download_leaves_no_destination(tmp_path):
    dest = tmp_path / "chunk.nc"
    with pytest.raises(ConnectionError):
        download_entry(FakeProduct(fail_after=4096), "chunk.nc", str(dest))
    assert not dest.exists()
    assert list(tmp_path.iterdir()) == []


def test_retry_after_failure_downloads_full_chunk(tmp_path):
    dest = tmp_path / "chunk.nc"
    with pytest.raises(ConnectionError):
        download_entry(FakeProduct(fail_after=4096), "chunk.nc", str(dest))
    download_entry(FakeProduct(), "chunk.nc", str(dest))
    assert dest.read_bytes() == PAYLOAD
    assert list(tmp_path.iterdir()) == [dest]
