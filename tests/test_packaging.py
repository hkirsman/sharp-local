"""What the standalone apps must carry (packaging/splat_transform_bundle.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent
HELPER_LICENSES = ("splat-transform.txt", "spz.txt", "fzstd.txt", "libwebp.txt", "bun.md")


@pytest.fixture
def bundle() -> ModuleType:
    path = REPO / "packaging" / "splat_transform_bundle.py"
    spec = importlib.util.spec_from_file_location("splat_transform_bundle", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_repo(root: Path) -> Path:
    for name in ("LICENSE", "ml-sharp/LICENSE", "ml-sharp/ACKNOWLEDGEMENTS"):
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_text("terms")
    (root / "vendor/splat-transform/licenses").mkdir(parents=True)
    return root


def test_license_files_are_bundled(bundle: ModuleType, tmp_path: Path) -> None:
    entries = bundle.license_files(_fake_repo(tmp_path))
    assert {(Path(src).relative_to(tmp_path).as_posix(), dest) for src, dest in entries} == {
        ("LICENSE", "licenses"),
        ("ml-sharp/LICENSE", "licenses/ml-sharp"),
        ("ml-sharp/ACKNOWLEDGEMENTS", "licenses/ml-sharp"),
        ("vendor/splat-transform/licenses", "licenses/splat-transform"),
    }


def test_missing_license_stops_the_build(bundle: ModuleType, tmp_path: Path) -> None:
    (_fake_repo(tmp_path) / "ml-sharp/LICENSE").unlink()
    with pytest.raises(SystemExit, match="LICENSE"):
        bundle.license_files(tmp_path)


@pytest.mark.parametrize("name", HELPER_LICENSES)
def test_helper_license_texts_are_in_the_repo(name: str) -> None:
    text = (REPO / "vendor/splat-transform/licenses" / name).read_text(encoding="utf-8")
    assert "copyright" in text.lower() or "licensed" in text
