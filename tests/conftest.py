"""Shared fixtures. The suite needs no SHARP model, GPU, PyTorch or ml-sharp."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from plyfile import PlyData, PlyElement

# Importing app.py attaches a log file under the user's home and the batch
# settings live there too. Point HOME at a throwaway folder before any test
# module imports them, so a test run never touches the real user files.
_SESSION_HOME = Path(tempfile.mkdtemp(prefix="sharp_local_tests_home_")).resolve()
os.environ["HOME"] = str(_SESSION_HOME)
os.environ["USERPROFILE"] = str(_SESSION_HOME)
os.environ.pop("LOCALAPPDATA", None)

SPLAT_PROPERTIES = (
    ["x", "y", "z"]
    + [f"f_dc_{i}" for i in range(3)]
    + ["opacity"]
    + [f"scale_{i}" for i in range(3)]
    + [f"rot_{i}" for i in range(4)]
)


def write_splat_ply(path: Path, count: int, *, sharp_extras: bool = True) -> Path:
    """Write a binary splat PLY shaped like the one SHARP's ``save_ply`` makes.

    With ``sharp_extras`` it also carries SHARP's metadata elements
    (image_size, intrinsic, ...), which GaussForge cannot read on its own.
    """
    vertices = np.zeros(count, dtype=[(name, "f4") for name in SPLAT_PROPERTIES])
    vertices["x"] = np.linspace(-1.0, 1.0, count, dtype="f4")
    vertices["z"] = 2.0
    vertices["rot_0"] = 1.0
    for i in range(3):
        vertices[f"scale_{i}"] = -4.0
    elements = [PlyElement.describe(vertices, "vertex")]
    if sharp_extras:
        image_size = np.array([(640,), (480,)], dtype=[("image_size", "u4")])
        frame = np.array([(1,), (count,)], dtype=[("frame", "i4")])
        color_space = np.array([(1,)], dtype=[("color_space", "u1")])
        elements += [
            PlyElement.describe(image_size, "image_size"),
            PlyElement.describe(frame, "frame"),
            PlyElement.describe(color_space, "color_space"),
        ]
    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData(elements).write(str(path))
    return path


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fresh home folder for one test (``Path.home()`` follows HOME)."""
    h = (tmp_path / "home").resolve()
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("USERPROFILE", str(h))
    return h


class FakeModelManager:
    """Stands in for ``ModelDownloadManager`` in route tests."""

    def __init__(self, state: str = "ready") -> None:
        self.state = state

    def is_ready(self) -> bool:
        return self.state == "ready"

    def status_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "percent": 100 if self.state == "ready" else 0,
            "bytes_downloaded": 0,
            "bytes_total": 0,
            "size_exact": False,
            "message": "",
            "error": None,
            "cache_path": None,
            "url": "https://example.invalid/sharp.pt",
        }
