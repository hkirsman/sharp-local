"""The batch tool's folder scan and command line, for what changes with the SPZ version."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pytest

from conftest import write_splat_ply
from sharp_local_batch import __main__ as cli
from sharp_local_batch import core
from sharp_local_batch.batch_runner import scan_jobs


@pytest.fixture(autouse=True)
def jpeg_is_supported(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real list comes from ml-sharp, which CI does not check out."""
    monkeypatch.setattr(core, "supported_image_suffixes", lambda: frozenset({".jpg"}))


def _photo_with_spz(folder: Path, name: str, version: int) -> Path:
    """A photo whose PLY was removed after its .spz (``version``) was written."""
    img = folder / f"{name}.jpg"
    img.write_bytes(b"jpeg")
    os.utime(img, (1000, 1000))
    ply = write_splat_ply(folder / f"{name}.ply", 10)
    spz = folder / f"{name}.spz"
    assert core.export_ply_to_spz(ply, spz, spz_version=version)
    ply.unlink()
    os.utime(spz, (2000, 2000))
    return img


@pytest.mark.parametrize("spz_only", [False, True])
def test_scan_queues_sidecars_in_the_other_version(tmp_path: Path, spz_only: bool) -> None:
    old = _photo_with_spz(tmp_path, "old", 3)
    _photo_with_spz(tmp_path, "done", 2)
    jobs, total = scan_jobs(
        tmp_path, False, force_all=False, export_spz=True, spz_only=spz_only, spz_version=2
    )
    assert total == 2
    assert jobs == [old]


def test_scan_without_a_version_keeps_version_3_current(tmp_path: Path) -> None:
    _photo_with_spz(tmp_path, "a", 3)
    jobs, _ = scan_jobs(tmp_path, False, force_all=False, export_spz=True)
    assert jobs == []


def _run_cli(monkeypatch: pytest.MonkeyPatch, *args: str) -> int:
    monkeypatch.setattr(sys, "argv", ["sharp_local_batch", *args])
    return cli._cli_main()


def test_cli_passes_the_spz_version_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    img = _photo_with_spz(tmp_path, "a", 3)
    monkeypatch.setattr(cli, "_ensure_model_ready_for_cli", lambda: 0)
    calls: list[dict[str, Any]] = []

    def update(path: Path, **kwargs: Any) -> core.PlySidecarResult:
        calls.append(kwargs)
        return core.PlySidecarResult(ok=True, image_path=path, ply_path=path, message="ok")

    monkeypatch.setattr(cli, "update_ply_sidecar", update)
    assert _run_cli(monkeypatch, "--folder", str(tmp_path), "--spz-version", "2") == 0
    assert [c["spz_version"] for c in calls] == [2]
    assert img.is_file()


def test_cli_spz_version_defaults_to_3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "a.jpg").write_bytes(b"jpeg")
    monkeypatch.setattr(cli, "_ensure_model_ready_for_cli", lambda: 0)
    calls: list[dict[str, Any]] = []

    def update(path: Path, **kwargs: Any) -> core.PlySidecarResult:
        calls.append(kwargs)
        return core.PlySidecarResult(ok=True, image_path=path, ply_path=path, message="ok")

    monkeypatch.setattr(cli, "update_ply_sidecar", update)
    assert _run_cli(monkeypatch, "--folder", str(tmp_path)) == 0
    assert [c["spz_version"] for c in calls] == [3]


@pytest.mark.parametrize(
    ("args", "expected"),
    [((), "uniform"), (("--decimation-method", "adaptive"), "adaptive")],
)
def test_cli_decimation_method_defaults_to_uniform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: tuple[str, ...], expected: str
) -> None:
    (tmp_path / "a.jpg").write_bytes(b"jpeg")
    monkeypatch.setattr(cli, "_ensure_model_ready_for_cli", lambda: 0)
    calls: list[dict[str, Any]] = []

    def update(path: Path, **kwargs: Any) -> core.PlySidecarResult:
        calls.append(kwargs)
        return core.PlySidecarResult(ok=True, image_path=path, ply_path=path, message="ok")

    monkeypatch.setattr(cli, "update_ply_sidecar", update)
    assert _run_cli(monkeypatch, "--folder", str(tmp_path), "--limit-splats", *args) == 0
    assert [c["decimation_method"] for c in calls] == [expected]


def test_cli_refuses_an_unknown_spz_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        _run_cli(monkeypatch, "--folder", str(tmp_path), "--spz-version", "4")
    assert exc.value.code == 2
    assert "--spz-version" in capsys.readouterr().err


@pytest.mark.parametrize(("args", "expected"), [((), 1536), (("--sharp-size", "2688"), 2688)])
def test_cli_passes_the_sharp_size_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: tuple[str, ...], expected: int
) -> None:
    (tmp_path / "a.jpg").write_bytes(b"jpeg")
    monkeypatch.setattr(cli, "_ensure_model_ready_for_cli", lambda: 0)
    calls: list[dict[str, Any]] = []

    def update(path: Path, **kwargs: Any) -> core.PlySidecarResult:
        calls.append(kwargs)
        return core.PlySidecarResult(ok=True, image_path=path, ply_path=path, message="ok")

    monkeypatch.setattr(cli, "update_ply_sidecar", update)
    assert _run_cli(monkeypatch, "--folder", str(tmp_path), *args) == 0
    assert [c["sharp_size"] for c in calls] == [expected]


def test_cli_refuses_an_unknown_sharp_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        _run_cli(monkeypatch, "--folder", str(tmp_path), "--sharp-size", "2112")
    assert exc.value.code == 2
    assert "--sharp-size" in capsys.readouterr().err
