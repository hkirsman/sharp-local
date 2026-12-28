# -*- mode: python ; coding: utf-8 -*-
"""Shared helpers for Sharp Local PyInstaller specs."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import pathlib
import sys

# License texts of the code inside the splat-transform helpers, and how to
# rebuild them with a changed Bun (its JavaScriptCore is under the LGPL).
HELPER_LICENSES = (
    "splat-transform.txt",
    "spz.txt",
    "fzstd.txt",
    "libwebp.txt",
    "bun.md",
    "bun-rebuild.md",
)


def splat_transform_binary(repo: pathlib.Path) -> tuple[str, str]:
    """Return ``(src_path, dest_dir)`` for Analysis.binaries, or exit if missing.

    Dest ``.`` places the file at the root of ``sys._MEIPASS`` so
    ``resolve_splat_transform_exe`` can find it when frozen.
    """
    vendor = repo / "vendor" / "splat-transform"
    version_file = vendor / "VERSION"
    if not version_file.is_file():
        raise SystemExit(
            f"Missing {version_file} - run: ./packaging/compile-splat-transform.sh"
        )
    version = version_file.read_text(encoding="utf-8").strip()
    if not version:
        raise SystemExit(f"Empty {version_file}")

    if sys.platform == "darwin":
        name = f"splat-transform-{version}-darwin-arm64"
    elif sys.platform == "win32":
        name = f"splat-transform-{version}-windows-x64.exe"
    else:
        raise SystemExit(
            f"No vendored splat-transform binary for platform {sys.platform!r}. "
            "Supported: darwin (arm64), win32 (x64)."
        )

    src = vendor / name
    if not src.is_file():
        raise SystemExit(
            f"Missing {src}\n"
            "Rebuild helpers with: ./packaging/compile-splat-transform.sh\n"
            "(requires bun + npm)"
        )
    return (str(src), ".")


def torchvision_extensions(package_dir: pathlib.Path | None = None) -> list[str]:
    """Return torchvision's compiled modules for hiddenimports, or exit if none.

    torchvision loads them by path, so PyInstaller cannot see them, and its own
    hook lists fixed names that torchvision 0.29 changed (``_C`` to
    ``_C_stable``). Without them SHARP fails to import in the built app.
    """
    if package_dir is None:
        spec = importlib.util.find_spec("torchvision")
        if spec is None or spec.origin is None:
            raise SystemExit("Missing torchvision - run: pip install -r requirements.txt")
        package_dir = pathlib.Path(spec.origin).parent
    suffixes = (*importlib.machinery.EXTENSION_SUFFIXES, ".so")
    names = {
        path.name.split(".")[0] for path in package_dir.iterdir() if path.name.endswith(suffixes)
    }
    if not any(name.startswith("_C") for name in names):
        raise SystemExit(f"No compiled torchvision operators (_C*) in {package_dir}")
    return [f"torchvision.{name}" for name in sorted(names)]


def license_files(repo: pathlib.Path) -> list[tuple[str, str]]:
    """Return ``(src_path, dest_dir)`` entries for Analysis.datas, or exit if missing.

    The apps ship ml-sharp's code and the splat-transform helper, whose terms
    ask for their notices to come along. They end up in ``licenses/``.
    """
    sources = {
        repo / "LICENSE": "licenses",
        repo / "ml-sharp" / "LICENSE": "licenses/ml-sharp",
        repo / "ml-sharp" / "ACKNOWLEDGEMENTS": "licenses/ml-sharp",
    }
    helper = repo / "vendor" / "splat-transform" / "licenses"
    sources.update({helper / name: "licenses/splat-transform" for name in HELPER_LICENSES})
    for src in sources:
        if not src.is_file():
            raise SystemExit(f"Missing {src}: the apps must include it")
    return [(str(src), dest) for src, dest in sources.items()]
