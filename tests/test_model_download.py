"""The SHARP checkpoint download manager (model_download.py).

No network and no torch: the checkpoint URL, the cache path and
``urllib.request.urlopen`` are replaced for each test.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable, Optional

import pytest

from sharp_local_batch import core
from sharp_local_batch import model_download as md

URL = "https://example.invalid/models/sharp_test.pt"


class FakeResponse:
    def __init__(
        self,
        payload: bytes,
        *,
        chunk: int = 4,
        length: Optional[int] = None,
        before_read: Optional[Callable[[int], None]] = None,
    ) -> None:
        self.payload = payload
        self.chunk = chunk
        self.headers = {"Content-Length": str(len(payload) if length is None else length)}
        self.before_read = before_read
        self.pos = 0
        self.reads = 0
        self.closed = False

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.closed = True

    def read(self, _size: int) -> bytes:
        if self.before_read is not None:
            self.before_read(self.reads)
        self.reads += 1
        data = self.payload[self.pos : self.pos + self.chunk]
        self.pos += len(data)
        return data

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    ckpt = tmp_path / "hub" / "checkpoints" / "sharp_test.pt"
    monkeypatch.setattr(md, "default_model_url", lambda: URL)
    monkeypatch.setattr(md, "checkpoint_cache_path", lambda url=None: ckpt)
    monkeypatch.setattr(md, "_fetch_remote_bytes", lambda url: 0)
    # Deleting unloads the predictor, which would import torch.
    monkeypatch.setattr(core, "unload_predictor", lambda: None)
    return ckpt


def _serve(monkeypatch: pytest.MonkeyPatch, make: Callable[[], Any]) -> list[str]:
    urls: list[str] = []

    def urlopen(req: Any, timeout: float = 0) -> Any:
        urls.append(req.full_url)
        return make()

    monkeypatch.setattr(md.urllib.request, "urlopen", urlopen)
    return urls


def test_checkpoint_filename() -> None:
    assert md.checkpoint_filename("https://cdn.example/a/b/sharp_2572gikvuh.pt?x=1") == "sharp_2572gikvuh.pt"
    with pytest.raises(RuntimeError):
        md.checkpoint_filename("https://cdn.example/a/b/model.bin")


def test_tmp_path_sits_next_to_checkpoint(cache: Path) -> None:
    assert md.checkpoint_tmp_path() == cache.with_name("sharp_test.pt.tmp")


def test_idle_without_checkpoint(cache: Path) -> None:
    mgr = md.ModelDownloadManager()
    assert mgr.is_ready() is False
    status = mgr.status_dict()
    assert status["state"] == "idle"
    assert status["percent"] == 0
    assert status["bytes_total"] == md.FALLBACK_BYTES
    assert status["size_exact"] is False
    assert status["cache_path"] is None
    assert status["url"] == URL


def test_ready_when_checkpoint_on_disk(cache: Path) -> None:
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"x" * 10)
    mgr = md.ModelDownloadManager()
    assert mgr.is_ready() is True
    status = mgr.status_dict()
    assert status["state"] == "ready"
    assert (status["percent"], status["bytes_total"], status["size_exact"]) == (100, 10, True)
    assert status["cache_path"] == str(cache)


def test_remote_size_probe_fills_total(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(md, "_fetch_remote_bytes", lambda url: 1234)
    mgr = md.ModelDownloadManager()
    mgr.status_dict()
    assert mgr._probe_thread is not None
    mgr._probe_thread.join(timeout=5)
    status = mgr.status_dict()
    assert (status["bytes_total"], status["size_exact"]) == (1234, True)


def test_download_sync(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"0123456789abcdef"
    urls = _serve(monkeypatch, lambda: FakeResponse(payload, chunk=5))
    progress: list[tuple[int, int, int]] = []
    mgr = md.ModelDownloadManager()
    mgr.download_sync(progress_cb=lambda done, total, pct: progress.append((done, total, pct)))

    assert urls == [URL]
    assert cache.read_bytes() == payload
    assert not md.checkpoint_tmp_path().exists()
    assert progress[0] == (5, 16, 31)
    assert all(pct <= 99 for _, _, pct in progress[:-1])
    assert progress[-1] == (16, 16, 100)
    status = mgr.status_dict()
    assert (status["state"], status["percent"], status["bytes_total"]) == ("ready", 100, 16)


def test_download_sync_when_ready_is_noop(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"x")
    urls = _serve(monkeypatch, lambda: FakeResponse(b"new"))
    md.ModelDownloadManager().download_sync()
    assert urls == []
    assert cache.read_bytes() == b"x"


def test_download_failure_sets_error_until_retry(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse() -> Any:
        raise OSError("connection reset")

    _serve(monkeypatch, refuse)
    mgr = md.ModelDownloadManager()
    with pytest.raises(OSError):
        mgr.download_sync()
    status = mgr.status_dict()
    assert status["state"] == "error"
    assert status["error"] == "connection reset"
    assert "connection reset" in status["message"]
    assert mgr.is_ready() is False

    # The error sticks across refreshes, then a new download clears it.
    assert mgr.status_dict()["state"] == "error"
    _serve(monkeypatch, lambda: FakeResponse(b"weights"))
    mgr.download_sync()
    status = mgr.status_dict()
    assert (status["state"], status["error"]) == ("ready", None)


def test_cancel_during_sync_download(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = md.ModelDownloadManager()

    def cancel_on_second_read(n: int) -> None:
        if n == 1:
            mgr.cancel_download()

    _serve(monkeypatch, lambda: FakeResponse(b"x" * 40, chunk=4, before_read=cancel_on_second_read))
    with pytest.raises(RuntimeError, match="Download cancelled"):
        mgr.download_sync()
    assert not cache.exists()
    assert not md.checkpoint_tmp_path().exists()
    status = mgr.status_dict()
    assert (status["state"], status["percent"], status["error"]) == ("idle", 0, None)


def test_cancel_when_idle_is_noop(cache: Path) -> None:
    mgr = md.ModelDownloadManager()
    assert mgr.cancel_download()["state"] == "idle"


def test_async_download_and_delete_while_running(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = threading.Event()
    release = threading.Event()

    def hold_first_read(n: int) -> None:
        if n == 0:
            started.set()
            assert release.wait(timeout=5)

    _serve(monkeypatch, lambda: FakeResponse(b"weights!", chunk=3, before_read=hold_first_read))
    mgr = md.ModelDownloadManager()
    mgr.ensure_download_async()
    worker = mgr._thread
    assert worker is not None
    assert started.wait(timeout=5)
    assert mgr.is_downloading() is True
    assert mgr.status_dict()["state"] == "downloading"

    mgr.ensure_download_async()  # second call does not start another worker
    assert mgr._thread is worker

    with pytest.raises(RuntimeError, match="download is in progress"):
        mgr.delete_checkpoint()

    release.set()
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert mgr.is_ready() is True
    assert cache.read_bytes() == b"weights!"


def test_async_download_failure(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse() -> Any:
        raise OSError("no route to host")

    _serve(monkeypatch, refuse)
    mgr = md.ModelDownloadManager()
    mgr.ensure_download_async()
    worker = mgr._thread
    assert worker is not None
    worker.join(timeout=5)
    status = mgr.status_dict()
    assert (status["state"], status["error"]) == ("error", "no route to host")


def test_delete_checkpoint(cache: Path) -> None:
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"x" * 7)
    md.checkpoint_tmp_path().write_bytes(b"y" * 3)
    mgr = md.ModelDownloadManager()
    assert mgr.is_ready()

    result = mgr.delete_checkpoint()
    assert result["deleted_bytes"] == 10
    assert result["deleted_paths"] == [str(cache), str(md.checkpoint_tmp_path())]
    assert not cache.exists()
    assert mgr.status_dict()["state"] == "idle"
    # Nothing left to delete is fine.
    assert mgr.delete_checkpoint() == {"deleted_bytes": 0, "deleted_paths": []}


def test_delete_refused_while_inference_runs(cache: Path) -> None:
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"x")
    mgr = md.ModelDownloadManager()
    with core.PREDICT_LOCK:
        with pytest.raises(RuntimeError, match="inference is running"):
            mgr.delete_checkpoint()
    assert cache.is_file()


def test_model_not_ready_error_code() -> None:
    err = md.ModelNotReadyError()
    assert err.code == "model_not_ready"
    assert isinstance(err, RuntimeError)
