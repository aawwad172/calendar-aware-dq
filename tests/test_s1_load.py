"""Download step: month lists, the 2026 lock, checksums and retries. No internet needed."""

import pytest
import requests

from steps import s1_load


class FakeResponse:
    def __init__(self, body: bytes, length: int | None = None):
        self.body = body
        self.headers = {"Content-Length": str(len(body) if length is None else length)}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def raise_for_status(self):
        pass

    def iter_content(self, size):
        yield self.body


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(s1_load.time, "sleep", lambda seconds: None)


def test_list_months_crosses_a_year():
    assert s1_load.list_months("2023-11", "2024-02") == ["2023-11", "2023-12", "2024-01", "2024-02"]
    assert len(s1_load.list_months("2022-01", "2025-12")) == 48


def test_2026_is_locked():
    with pytest.raises(PermissionError):
        s1_load.list_months("2025-12", "2026-01")
    with pytest.raises(PermissionError):
        s1_load.month_path("2026-01")
    assert s1_load.month_path("2026-01", allow_holdout=True).parent.name == "holdout"
    assert s1_load.month_path("2025-12").parent.name == "raw"


def test_is_current_needs_a_matching_checksum(tmp_path):
    file = tmp_path / "a.parquet"
    file.write_bytes(b"abc")
    entry = {"sha256": s1_load.sha256_of(file)}
    assert s1_load.is_current(file, entry)
    assert not s1_load.is_current(file, None)
    file.write_bytes(b"damaged")
    assert not s1_load.is_current(file, entry)


def test_download_retries_after_failure_and_short_file(tmp_path, monkeypatch):
    answers = [requests.ConnectionError(), FakeResponse(b"ab", length=5), FakeResponse(b"abcde")]

    def fake_get(*args, **kwargs):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(s1_load.requests, "get", fake_get)
    target = tmp_path / "a.parquet"
    s1_load.download_file("http://x", target, retries=3, timeout=1)
    assert target.read_bytes() == b"abcde"
    assert list(tmp_path.iterdir()) == [target]


def test_failed_download_leaves_nothing_behind(tmp_path, monkeypatch):
    monkeypatch.setattr(s1_load.requests, "get", lambda *a, **k: FakeResponse(b"ab", length=5))
    with pytest.raises(OSError):
        s1_load.download_file("http://x", tmp_path / "a.parquet", retries=2, timeout=1)
    assert list(tmp_path.iterdir()) == []


def test_manifest_round_trip(tmp_path):
    path = tmp_path / "manifest.csv"
    row = dict.fromkeys(s1_load.MANIFEST_FIELDS, "1") | {"file": "a"}
    s1_load.write_manifest(path, {"a": row})
    assert s1_load.read_manifest(path) == {"a": row}
