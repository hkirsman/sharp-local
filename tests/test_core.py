"""Plain helpers in sharp_local_batch/core.py: PLY I/O, splat-transform, paths."""

from __future__ import annotations

import gzip
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from conftest import write_splat_ply
from sharp_local_batch import core


# --- PLY header and SPZ export ----------------------------------------------


def test_count_ply_vertices_reads_binary_ply(tmp_path: Path) -> None:
    ply = write_splat_ply(tmp_path / "s.ply", 123)
    assert core.count_ply_vertices(ply) == 123


def test_count_ply_vertices_ascii_header(tmp_path: Path) -> None:
    ply = tmp_path / "s.ply"
    ply.write_text(
        "ply\nformat ascii 1.0\n\nelement vertex 7\nproperty float x\n"
        "element face 2\nend_header\n0\n",
        encoding="ascii",
    )
    assert core.count_ply_vertices(ply) == 7


@pytest.mark.parametrize(
    "header",
    [
        "ply\nformat ascii 1.0\nelement face 2\nend_header\n",
        "ply\nformat ascii 1.0\nelement vertex lots\nend_header\n",
        # A vertex line after end_header is body data, not header.
        "ply\nformat ascii 1.0\nend_header\nelement vertex 3\n",
    ],
)
def test_count_ply_vertices_rejects_bad_header(tmp_path: Path, header: str) -> None:
    ply = tmp_path / "s.ply"
    ply.write_text(header, encoding="ascii")
    with pytest.raises(ValueError):
        core.count_ply_vertices(ply)


def test_export_ply_to_spz_handles_sharp_metadata(tmp_path: Path) -> None:
    """SHARP's extra PLY elements are dropped so GaussForge can read the file."""
    ply = write_splat_ply(tmp_path / "s.ply", 50, sharp_extras=True)
    spz = tmp_path / "nested" / "s.spz"
    assert core.export_ply_to_spz(ply, spz) is True
    assert spz.read_bytes()[:2] == b"\x1f\x8b"
    assert ply.is_file()


def _spz_version(data: bytes) -> int:
    """Version field of an SPZ file's header (magic, then version, little-endian)."""
    header = gzip.decompress(data)[:8]
    assert header[:4] == b"NGSP"
    return int.from_bytes(header[4:8], "little")


@pytest.mark.parametrize("version", core.SPZ_VERSIONS)
def test_export_ply_to_spz_writes_the_asked_version(tmp_path: Path, version: int) -> None:
    ply = write_splat_ply(tmp_path / "s.ply", 50, sharp_extras=True)
    spz = tmp_path / "s.spz"
    assert core.export_ply_to_spz(ply, spz, spz_version=version) is True
    assert _spz_version(spz.read_bytes()) == version


def test_export_ply_to_spz_defaults_to_version_3(tmp_path: Path) -> None:
    ply = write_splat_ply(tmp_path / "s.ply", 50)
    spz = tmp_path / "s.spz"
    assert core.export_ply_to_spz(ply, spz) is True
    assert _spz_version(spz.read_bytes()) == 3


def test_spz_version_of_reads_the_header(tmp_path: Path) -> None:
    ply = write_splat_ply(tmp_path / "s.ply", 20)
    for version in core.SPZ_VERSIONS:
        spz = tmp_path / f"v{version}.spz"
        core.export_ply_to_spz(ply, spz, spz_version=version)
        assert core.spz_version_of(spz) == version


@pytest.mark.parametrize(
    "content", [b"", b"not gzip at all", gzip.compress(b"PLY!\x02\x00\x00\x00")]
)
def test_spz_version_of_unreadable_is_none(tmp_path: Path, content: bytes) -> None:
    spz = tmp_path / "s.spz"
    spz.write_bytes(content)
    assert core.spz_version_of(spz) is None
    assert core.spz_version_of(tmp_path / "missing.spz") is None


def test_spz_version_of_a_truncated_file_is_none(tmp_path: Path) -> None:
    """A cut-off file whose header survived is not current: its trailer is gone."""
    ply = write_splat_ply(tmp_path / "s.ply", 500)
    spz = tmp_path / "s.spz"
    core.export_ply_to_spz(ply, spz, spz_version=3)
    spz.write_bytes(spz.read_bytes()[:-40])
    assert core.spz_version_of(spz) is None


def test_spz_version_of_a_header_alone_is_none(tmp_path: Path) -> None:
    """Magic, version 3 and 10 splats promised, but no splats."""
    spz = tmp_path / "s.spz"
    spz.write_bytes(gzip.compress(b"NGSP" + (3).to_bytes(4, "little") + (10).to_bytes(4, "little") + bytes(4)))
    assert core.spz_version_of(spz) is None


def _hand_spz(version: int, points: int, sh_degree: int, per_point: int) -> bytes:
    header = b"NGSP" + version.to_bytes(4, "little") + points.to_bytes(4, "little")
    return gzip.compress(header + bytes([sh_degree, 12, 0, 0]) + bytes(points * per_point))


def test_spz_version_of_reads_sh_degree_4(tmp_path: Path) -> None:
    """Version 3 allows SH degree 4: 24 coefficients per colour, 9 + 1 + 3 + 3 + 4 + 72
    bytes a splat."""
    spz = tmp_path / "s.spz"
    spz.write_bytes(_hand_spz(3, 5, 4, 92))
    assert core.spz_version_of(spz) == 3
    spz.write_bytes(_hand_spz(3, 5, 5, 92))  # no such degree
    assert core.spz_version_of(spz) is None


def test_rewrite_spz_version_from_the_spz_itself(tmp_path: Path) -> None:
    ply = write_splat_ply(tmp_path / "s.ply", 20)
    spz = tmp_path / "s.spz"
    core.export_ply_to_spz(ply, spz, spz_version=3)
    ply.unlink()
    assert core.rewrite_spz_version(spz, 2) is True
    assert core.spz_version_of(spz) == 2
    assert not (tmp_path / "s.spz.tmp").exists()


def test_rewrite_spz_version_leaves_a_bad_file_alone(tmp_path: Path) -> None:
    spz = tmp_path / "s.spz"
    spz.write_bytes(b"not an spz")
    assert core.rewrite_spz_version(spz, 2) is False
    assert spz.read_bytes() == b"not an spz"


def test_export_ply_to_spz_fails_on_garbage(tmp_path: Path) -> None:
    ply = tmp_path / "s.ply"
    ply.write_bytes(b"definitely not a ply")
    spz = tmp_path / "s.spz"
    assert core.export_ply_to_spz(ply, spz) is False
    assert not spz.exists()


# --- splat-transform helper ---------------------------------------------------


class FakeRun:
    """Replaces ``subprocess.run`` and records each command line."""

    def __init__(self, *, returncode: int = 0, write_output: bool = True, count: int = 5,
                 raise_exc: BaseException | None = None) -> None:
        self.returncode = returncode
        self.write_output = write_output
        self.count = count
        self.raise_exc = raise_exc
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        self.calls.append((list(cmd), kwargs))
        if self.raise_exc is not None:
            raise self.raise_exc
        if self.write_output and self.returncode == 0:
            write_splat_ply(Path(cmd[-1]), self.count, sharp_extras=False)
        return subprocess.CompletedProcess(cmd, self.returncode, stdout="", stderr="boom")


@pytest.fixture
def helper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    exe = tmp_path / "bin" / "splat-transform-9.9.9-test"
    exe.parent.mkdir()
    exe.write_text("#!/bin/sh\n", encoding="utf-8")
    exe.chmod(0o755)
    monkeypatch.setattr(core, "resolve_splat_transform_exe", lambda: exe)
    return exe


@pytest.fixture
def scene(tmp_path: Path) -> Path:
    return write_splat_ply(tmp_path / "scene" / "photo.ply", 40)


def _leftovers(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir() if p.name.startswith("._splat_decimated_"))


def test_decimate_command_line_and_result(
    helper: Path, scene: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeRun(count=12)
    monkeypatch.setattr(core.subprocess, "run", fake)
    assert core.decimate_ply_splat_transform(scene, 12, timeout_sec=99) is True

    (cmd, kwargs), = fake.calls
    # Workers cannot start in the compiled helper; on Windows Uniform hung on them.
    assert cmd[:5] == [str(helper), "-g", "cpu", "--max-workers", "0"]
    # Spill files go to a temporary folder, not beside the photos, and it is removed.
    assert cmd[5] == "--scratch-dir"
    scratch = Path(cmd[6])
    assert scratch.parent != scene.parent
    assert not scratch.exists()
    assert cmd[7:10] == [str(scene), "--decimate", "12"]
    tmp_out = Path(cmd[10])
    assert tmp_out.parent == scene.parent
    assert tmp_out.name.startswith("._splat_decimated_photo_")
    assert kwargs["timeout"] == 99
    assert kwargs["capture_output"] is True
    assert core.count_ply_vertices(scene) == 12
    assert _leftovers(scene.parent) == []


def test_adaptive_decimation_asks_for_decimate_adaptive(
    helper: Path, scene: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeRun(count=12)
    monkeypatch.setattr(core.subprocess, "run", fake)
    assert core.decimate_ply_splat_transform(scene, 12, adaptive=True) is True
    (cmd, _), = fake.calls
    assert cmd[7:10] == [str(scene), "--decimate-adaptive", "12"]
    assert "--decimate" not in cmd


def test_decimate_without_a_temporary_folder_cleans_up(
    helper: Path, scene: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_temp_dir(**_kwargs: object) -> str:
        raise OSError("No usable temporary directory found")

    monkeypatch.setattr(core.tempfile, "mkdtemp", no_temp_dir)
    run = FakeRun()
    monkeypatch.setattr(core.subprocess, "run", run)
    before = scene.read_bytes()

    assert core.decimate_ply_splat_transform(scene, 5) is False
    assert run.calls == []
    assert scene.read_bytes() == before
    assert _leftovers(scene.parent) == []


@pytest.mark.skipif(sys.platform == "win32", reason="no executable bit on Windows")
def test_decimate_restores_missing_executable_bit(
    helper: Path, scene: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#34: a checkout can drop the helper's executable bit."""
    helper.chmod(0o644)
    monkeypatch.setattr(core.subprocess, "run", FakeRun())
    assert core.decimate_ply_splat_transform(scene, 5) is True
    assert helper.stat().st_mode & stat.S_IXUSR
    assert os.access(helper, os.X_OK)


@pytest.mark.parametrize(
    "fake",
    [
        FakeRun(returncode=1),
        FakeRun(write_output=False),
        FakeRun(raise_exc=subprocess.TimeoutExpired(cmd="splat-transform", timeout=1)),
    ],
    ids=["nonzero-exit", "no-output", "timeout"],
)
def test_decimate_failure_leaves_ply_untouched(
    helper: Path, scene: Path, monkeypatch: pytest.MonkeyPatch, fake: FakeRun
) -> None:
    before = scene.read_bytes()
    monkeypatch.setattr(core.subprocess, "run", fake)
    assert core.decimate_ply_splat_transform(scene, 5) is False
    assert scene.read_bytes() == before
    assert _leftovers(scene.parent) == []


def test_decimate_without_helper(scene: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(core, "resolve_splat_transform_exe", lambda: None)
    fake = FakeRun()
    monkeypatch.setattr(core.subprocess, "run", fake)
    assert core.decimate_ply_splat_transform(scene, 5) is False
    assert fake.calls == []


def test_resolve_helper_prefers_newest_vendored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vendor = tmp_path / "vendor"
    vendor.mkdir()
    for version in ("3.2.0", "3.3.0"):
        (vendor / f"splat-transform-{version}-test-os").write_text("", encoding="utf-8")
    monkeypatch.setattr(core, "_splat_transform_vendor_dir", lambda: vendor)
    monkeypatch.setattr(core, "_splat_transform_platform_names", lambda: ["splat-transform-*-test-os"])
    monkeypatch.setattr(core.shutil, "which", lambda name: "/should/not/be/used")
    assert core.resolve_splat_transform_exe() == (vendor / "splat-transform-3.3.0-test-os").resolve()


def test_resolve_helper_falls_back_to_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    on_path = tmp_path / "splat-transform"
    on_path.write_text("", encoding="utf-8")
    monkeypatch.setattr(core, "_splat_transform_vendor_dir", lambda: tmp_path / "empty")
    monkeypatch.setattr(core.shutil, "which", lambda name: str(on_path))
    assert core.resolve_splat_transform_exe() == on_path.resolve()

    monkeypatch.setattr(core.shutil, "which", lambda name: None)
    assert core.resolve_splat_transform_exe() is None


def test_vendored_helpers_match_platform_globs() -> None:
    """The real vendor/ folder has a helper for each platform we ship."""
    vendor = core._splat_transform_vendor_dir()
    assert list(vendor.glob("splat-transform-*-darwin-arm64"))
    assert list(vendor.glob("splat-transform-*-windows-x64.exe"))


# --- output paths -------------------------------------------------------------


def test_sidecar_next_to_image(tmp_path: Path) -> None:
    img = tmp_path / "photos" / "IMG_0001.HEIC"
    assert core.sidecar_ply_path(img) == tmp_path / "photos" / "IMG_0001.ply"
    assert core.output_ply_path_for_job(
        img, mirror_output_root=None, mirror_input_root=None
    ) == (tmp_path / "photos" / "IMG_0001.ply").resolve()


def test_mirror_under_home_keeps_home_relative_tree(home: Path, tmp_path: Path) -> None:
    library = home / "Pictures" / "Photos Library.photoslibrary"
    img = library / "originals" / "A" / "IMG_1.jpeg"
    out = tmp_path / "mirror"
    path = core.output_ply_path_for_job(
        img, mirror_output_root=out, mirror_input_root=library / "originals"
    )
    assert path == out.resolve() / "Pictures" / "Photos Library.photoslibrary" / "originals" / "A" / "IMG_1.ply"


def test_mirror_outside_home_is_relative_to_input_root(home: Path, tmp_path: Path) -> None:
    volume = tmp_path / "Volumes" / "Disk"
    img = volume / "trip" / "day1" / "shot.png"
    out = tmp_path / "mirror"
    path = core.output_ply_path_for_job(img, mirror_output_root=out, mirror_input_root=volume)
    assert path == out.resolve() / "trip" / "day1" / "shot.ply"


def test_mirror_outside_home_and_input_root_fails(home: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Cannot mirror PLY path"):
        core.mirrored_ply_path(tmp_path / "elsewhere" / "x.jpg", tmp_path / "input", tmp_path / "out")


def test_mirror_needs_input_root(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="mirror_input_root is required"):
        core.output_ply_path_for_job(
            tmp_path / "x.jpg", mirror_output_root=tmp_path / "out", mirror_input_root=None
        )


def test_photos_library_scan_root(tmp_path: Path) -> None:
    plain = tmp_path / "Pictures"
    plain.mkdir()
    assert core.is_photos_library_bundle(plain) is False
    assert core.effective_batch_scan_root(plain) == plain.resolve()

    library = tmp_path / "Photos Library.photoslibrary"
    library.mkdir()
    assert core.is_photos_library_bundle(library) is True
    assert core.effective_batch_scan_root(library) == library.resolve()
    (library / "Masters").mkdir()
    assert core.effective_batch_scan_root(library) == library.resolve() / "Masters"
    (library / "originals").mkdir()
    assert core.effective_batch_scan_root(library) == library.resolve() / "originals"


def test_list_image_paths_skips_hidden_and_unsupported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(core, "supported_image_suffixes", lambda: frozenset({".jpg", ".png"}))
    for rel in ("b.JPG", "a.png", "notes.txt", ".hidden.jpg", "sub/c.jpg", ".cache/d.jpg"):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")
    names = lambda paths: [p.relative_to(tmp_path.resolve()).as_posix() for p in paths]
    assert names(core.list_image_paths(tmp_path.resolve(), recursive=False)) == ["a.png", "b.JPG"]
    assert names(core.list_image_paths(tmp_path.resolve(), recursive=True)) == [
        "a.png",
        "b.JPG",
        "sub/c.jpg",
    ]


# --- freshness checks and PLY removal ----------------------------------------


def _touch(path: Path, mtime: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(b"")
    os.utime(path, (mtime, mtime))
    return path


def _spz(path: Path, mtime: float, version: int = core.DEFAULT_SPZ_VERSION) -> Path:
    """A real .spz in ``version``: freshness checks read its header."""
    ply = write_splat_ply(path.with_name(path.stem + "-source.ply"), 10)
    assert core.export_ply_to_spz(ply, path, spz_version=version)
    ply.unlink()
    return _touch(path, mtime)


def test_needs_ply_refresh(tmp_path: Path) -> None:
    img = _touch(tmp_path / "a.jpg", 1000)
    ply = tmp_path / "a.ply"
    assert core.needs_ply_refresh(img) is True
    _touch(ply, 2000)
    assert core.needs_ply_refresh(img) is False
    assert core.needs_ply_refresh(img, require_spz=True) is True  # no .spz yet
    _spz(tmp_path / "a.spz", 2000)
    assert core.needs_ply_refresh(img, require_spz=True) is False
    assert core.needs_ply_refresh(img, require_spz=True, spz_version=2) is True
    _touch(img, 3000)  # photo edited after the splat was made
    assert core.needs_ply_refresh(img) is True


def test_needs_ply_refresh_spz_only_left(tmp_path: Path) -> None:
    """The PLY was removed after export; a current .spz counts as done."""
    img = _touch(tmp_path / "a.jpg", 1000)
    _spz(tmp_path / "a.spz", 2000)
    assert core.needs_ply_refresh(img, require_spz=True) is False
    assert core.needs_ply_refresh(img, require_spz=True, spz_version=2) is True
    assert core.needs_ply_refresh(img, require_spz=False) is True
    _touch(img, 3000)
    assert core.needs_ply_refresh(img, require_spz=True) is True


def test_needs_spz_refresh(tmp_path: Path) -> None:
    ply = tmp_path / "a.ply"
    assert core.needs_spz_refresh(ply) is False  # nothing to convert
    _touch(ply, 2000)
    assert core.needs_spz_refresh(ply) is True
    _spz(tmp_path / "a.spz", 1000)
    assert core.needs_spz_refresh(ply) is True  # stale
    _touch(tmp_path / "a.spz", 2000)
    assert core.needs_spz_refresh(ply) is False
    assert core.needs_spz_refresh(ply, spz_version=2) is True  # other version


def test_an_unreadable_spz_is_not_up_to_date(tmp_path: Path) -> None:
    img = _touch(tmp_path / "a.jpg", 1000)
    _touch(tmp_path / "a.spz", 2000)  # empty, as an interrupted write leaves it
    assert core.is_spz_current_for_image(tmp_path / "a.ply", img) is False


def test_try_remove_ply_after_spz(tmp_path: Path) -> None:
    ply = _touch(tmp_path / "a.ply", 1000)
    spz = tmp_path / "a.spz"
    assert core.try_remove_ply_after_spz(ply, spz, remove_requested=False) == (False, None)
    assert core.try_remove_ply_after_spz(ply, None, remove_requested=True) == (False, None)
    assert core.try_remove_ply_after_spz(ply, spz, remove_requested=True) == (
        False,
        "PLY kept (.spz missing after export)",
    )
    assert ply.is_file()
    _touch(spz, 1000)
    assert core.try_remove_ply_after_spz(ply, spz, remove_requested=True) == (True, None)
    assert not ply.exists()


# --- update_ply_sidecar paths that skip inference ----------------------------


@pytest.fixture
def no_inference(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("SHARP inference should not run")

    monkeypatch.setattr(core, "process_image_to_sidecar_ply", fail)


def test_update_skips_current_ply(tmp_path: Path, no_inference: None) -> None:
    img = _touch(tmp_path / "a.jpg", 1000)
    ply = write_splat_ply(tmp_path / "a.ply", 5)
    os.utime(ply, (2000, 2000))
    result = core.update_ply_sidecar(img, skip_up_to_date=True, export_spz=False)
    assert result.ok and result.skipped
    assert result.message == "Skipped (PLY up to date)"
    assert result.elapsed_seconds is not None


def test_update_skips_when_only_current_spz_left(tmp_path: Path, no_inference: None) -> None:
    img = _touch(tmp_path / "a.jpg", 1000)
    _spz(tmp_path / "a.spz", 2000)
    result = core.update_ply_sidecar(img, skip_up_to_date=True, export_spz=True)
    assert result.ok and result.skipped
    assert result.spz_path == (tmp_path / "a.spz").resolve()


def test_update_tops_up_missing_spz_and_removes_ply(tmp_path: Path, no_inference: None) -> None:
    img = _touch(tmp_path / "a.jpg", 1000)
    ply = write_splat_ply(tmp_path / "a.ply", 30)
    os.utime(ply, (2000, 2000))
    result = core.update_ply_sidecar(
        img, skip_up_to_date=True, export_spz=True, remove_ply_after_spz=True
    )
    assert result.ok and not result.skipped
    assert result.splat_count == 30
    assert result.ply_removed is True
    assert (tmp_path / "a.spz").is_file()
    assert not ply.exists()


@pytest.mark.parametrize(("method", "adaptive"), [("uniform", False), ("adaptive", True)])
def test_update_spz_only_decimates_existing_ply(
    tmp_path: Path,
    no_inference: None,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    adaptive: bool,
) -> None:
    img = _touch(tmp_path / "a.jpg", 1000)
    ply = write_splat_ply(tmp_path / "a.ply", 30)
    calls: list[tuple[int, bool]] = []

    def decimate(path: Path, target: int, *, adaptive: bool = False) -> bool:
        calls.append((target, adaptive))
        write_splat_ply(path, target)
        return True

    monkeypatch.setattr(core, "decimate_ply_splat_transform", decimate)
    result = core.update_ply_sidecar(
        img,
        skip_up_to_date=False,
        export_spz=True,
        spz_only=True,
        limit_splats=True,
        max_splats=10,
        decimation_method=method,
        remove_ply_after_spz=False,
    )
    assert result.ok
    assert calls == [(10, adaptive)]
    assert (result.splat_count, result.splat_count_full, result.limit_applied) == (10, 30, True)
    assert ply.is_file() and (tmp_path / "a.spz").is_file()


@pytest.mark.parametrize("spz_only", [False, True])
def test_update_rewrites_spz_in_other_version_without_inference(
    tmp_path: Path, no_inference: None, spz_only: bool
) -> None:
    """The PLY was removed after export: switching the version needs no new render."""
    img = _touch(tmp_path / "a.jpg", 1000)
    spz = _spz(tmp_path / "a.spz", 2000, version=3)
    result = core.update_ply_sidecar(
        img, skip_up_to_date=True, export_spz=True, spz_only=spz_only, spz_version=2
    )
    assert result.ok and not result.skipped
    assert result.message == "SPZ rewritten as v2 (no new render)"
    assert core.spz_version_of(spz) == 2


def test_update_rewrites_spz_in_other_version_from_its_ply(
    tmp_path: Path, no_inference: None
) -> None:
    img = _touch(tmp_path / "a.jpg", 1000)
    ply = write_splat_ply(tmp_path / "a.ply", 30)
    os.utime(ply, (2000, 2000))
    _spz(tmp_path / "a.spz", 3000, version=3)
    result = core.update_ply_sidecar(
        img, skip_up_to_date=True, export_spz=True, remove_ply_after_spz=False, spz_version=2
    )
    assert result.ok and not result.skipped
    assert core.spz_version_of(tmp_path / "a.spz") == 2
    assert ply.is_file()


def test_update_skips_spz_already_in_the_asked_version(
    tmp_path: Path, no_inference: None
) -> None:
    img = _touch(tmp_path / "a.jpg", 1000)
    _spz(tmp_path / "a.spz", 2000, version=2)
    result = core.update_ply_sidecar(img, skip_up_to_date=True, export_spz=True, spz_version=2)
    assert result.ok and result.skipped


def test_update_spz_only_requires_export(tmp_path: Path, no_inference: None) -> None:
    img = _touch(tmp_path / "a.jpg", 1000)
    result = core.update_ply_sidecar(img, skip_up_to_date=False, export_spz=False, spz_only=True)
    assert not result.ok
    assert "requires Export SPZ" in result.message


# --- formatting ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0, "0.00s"),
        (-3, "0.00s"),
        (33.2, "33.20s"),
        (59.999, "1m 0.00s"),
        (684.83, "11m 24.83s"),
        (3605, "1h 0m 5.00s"),
    ],
)
def test_format_elapsed_for_log(seconds: float, expected: str) -> None:
    assert core.format_elapsed_for_log(seconds) == expected


class _FakeDevice:
    def __init__(self, available: bool, fail: bool = False) -> None:
        self.available = available
        self.fail = fail
        self.emptied = 0

    def is_available(self) -> bool:
        return self.available

    def empty_cache(self) -> None:
        if self.fail:
            raise RuntimeError("driver said no")
        self.emptied += 1


class _FakeTorch:
    """Just the parts of ``torch`` that release_gpu_memory touches."""

    def __init__(self, *, cuda: bool = False, mps: bool = False, fail: bool = False) -> None:
        self.cuda = _FakeDevice(cuda, fail)
        self.mps = _FakeDevice(mps, fail)
        self.backends = type("Backends", (), {"mps": self.mps})()


@pytest.mark.parametrize("cuda, mps", [(False, True), (True, False), (False, False)])
def test_release_gpu_memory_empties_the_available_device(
    monkeypatch: pytest.MonkeyPatch, cuda: bool, mps: bool
) -> None:
    torch = _FakeTorch(cuda=cuda, mps=mps)
    monkeypatch.setitem(sys.modules, "torch", torch)

    core.release_gpu_memory()

    assert torch.cuda.emptied == int(cuda)
    assert torch.mps.emptied == int(mps)


def test_release_gpu_memory_never_imports_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    core.release_gpu_memory()
    assert "torch" not in sys.modules


def test_release_gpu_memory_swallows_driver_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", _FakeTorch(mps=True, fail=True))
    core.release_gpu_memory()  # must not raise: the splat is already made


def test_gpu_turn_holds_the_lock_and_releases_memory_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    monkeypatch.setattr(
        core, "release_gpu_memory",
        lambda: events.append(f"release locked={core.PREDICT_LOCK.locked()}"),
    )

    with core.gpu_turn():
        events.append(f"job locked={core.PREDICT_LOCK.locked()}")

    assert events == ["job locked=True", "release locked=True"]
    assert not core.PREDICT_LOCK.locked()


def test_gpu_turn_releases_memory_when_the_job_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    released: list[int] = []
    monkeypatch.setattr(core, "release_gpu_memory", lambda: released.append(1))

    with pytest.raises(RuntimeError):
        with core.gpu_turn():
            raise RuntimeError("out of memory")

    assert released == [1]
    assert not core.PREDICT_LOCK.locked()


# --- SHARP size ---------------------------------------------------------------


def test_sharp_sizes_are_ones_the_encoder_can_split() -> None:
    from sharp_local_batch import sharp_post

    assert core.DEFAULT_SHARP_SIZE == core.SHARP_SIZES[0] == sharp_post.STOCK_SIZE
    assert all(sharp_post.is_valid_size(s) for s in core.SHARP_SIZES)


def test_unknown_sharp_size_fails_before_sharp_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(core, "supported_image_suffixes", lambda: frozenset({".jpg"}))

    def fail() -> None:
        raise AssertionError("SHARP should not load")

    monkeypatch.setattr(core, "ensure_sharp_imports", fail)
    img = _touch(tmp_path / "a.jpg", 1000)
    result = core.process_image_to_sidecar_ply(img, sharp_size=2112, export_spz=False)
    assert not result.ok
    assert result.message == "SHARP size must be one of 1536, 2688"


@pytest.mark.parametrize("spz_only", [False, True])
def test_update_passes_the_sharp_size_to_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spz_only: bool
) -> None:
    sizes: list[int] = []

    def process(image_path: Path, **kwargs: Any) -> core.PlySidecarResult:
        sizes.append(kwargs["sharp_size"])
        return core.PlySidecarResult(ok=True, image_path=image_path, ply_path=image_path, message="ok")

    monkeypatch.setattr(core, "process_image_to_sidecar_ply", process)
    img = _touch(tmp_path / "a.jpg", 1000)
    core.update_ply_sidecar(img, skip_up_to_date=False, spz_only=spz_only, sharp_size=2688)
    assert sizes == [2688]
