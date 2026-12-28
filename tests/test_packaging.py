"""What the standalone apps must carry (packaging/splat_transform_bundle.py)."""

from __future__ import annotations

import importlib.machinery
import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent
HELPERS = "vendor/splat-transform/licenses"
HELPER_LICENSES = (
    "splat-transform.txt",
    "spz.txt",
    "fzstd.txt",
    "libwebp.txt",
    "bun.md",
    "bun-rebuild.md",
)


@pytest.fixture
def bundle() -> ModuleType:
    path = REPO / "packaging" / "splat_transform_bundle.py"
    spec = importlib.util.spec_from_file_location("splat_transform_bundle", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_repo(root: Path) -> Path:
    helpers = [f"{HELPERS}/{name}" for name in HELPER_LICENSES]
    for name in ("LICENSE", "ml-sharp/LICENSE", "ml-sharp/ACKNOWLEDGEMENTS", *helpers):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("terms")
    return root


def test_license_files_are_bundled(bundle: ModuleType, tmp_path: Path) -> None:
    entries = bundle.license_files(_fake_repo(tmp_path))
    assert {(Path(src).relative_to(tmp_path).as_posix(), dest) for src, dest in entries} == {
        ("LICENSE", "licenses"),
        ("ml-sharp/LICENSE", "licenses/ml-sharp"),
        ("ml-sharp/ACKNOWLEDGEMENTS", "licenses/ml-sharp"),
    } | {(f"{HELPERS}/{name}", "licenses/splat-transform") for name in HELPER_LICENSES}


@pytest.mark.parametrize("name", ["ml-sharp/LICENSE", f"{HELPERS}/spz.txt"])
def test_missing_license_stops_the_build(bundle: ModuleType, tmp_path: Path, name: str) -> None:
    (_fake_repo(tmp_path) / name).unlink()
    with pytest.raises(SystemExit, match=Path(name).name):
        bundle.license_files(tmp_path)


@pytest.mark.parametrize("names", [("_C", "image"), ("_C_stable", "image_stable")])
def test_torchvision_extensions_are_found_by_any_name(
    bundle: ModuleType, tmp_path: Path, names: tuple[str, str]
) -> None:
    suffix = importlib.machinery.EXTENSION_SUFFIXES[0]
    for name in names:
        (tmp_path / f"{name}{suffix}").touch()
    (tmp_path / "extension.py").touch()
    (tmp_path / "zlib.dll").touch()
    assert bundle.torchvision_extensions(tmp_path) == [f"torchvision.{name}" for name in names]


def test_missing_torchvision_operators_stop_the_build(bundle: ModuleType, tmp_path: Path) -> None:
    (tmp_path / f"image{importlib.machinery.EXTENSION_SUFFIXES[0]}").touch()
    with pytest.raises(SystemExit, match="_C"):
        bundle.torchvision_extensions(tmp_path)


@pytest.mark.parametrize("name", HELPER_LICENSES)
def test_helper_license_texts_are_in_the_repo(name: str) -> None:
    text = (REPO / HELPERS / name).read_text(encoding="utf-8")
    assert "copyright" in text.lower() or "licensed" in text or "LGPL" in text
