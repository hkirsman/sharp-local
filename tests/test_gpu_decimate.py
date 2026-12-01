"""Fast (GPU) decimation: which GPU it runs on, and taking turns with inference.

Needs no PyTorch or GPU: a stand-in ``torch`` module answers which GPUs exist.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from plyfile import PlyData, PlyElement

from sharp_local_batch import core, gpu_decimate


def fake_torch(*, cuda: bool, mps: bool | None) -> Any:
    """A ``torch`` stand-in; ``mps=None`` is a build without the MPS backend."""
    backends = SimpleNamespace()
    if mps is not None:
        backends.mps = SimpleNamespace(is_available=lambda: mps)
    return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda), backends=backends)


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [
        (True, True, "cuda"),
        (True, None, "cuda"),
        (False, True, "mps"),
        (False, False, None),
        (False, None, None),
    ],
)
def test_cuda_first_then_mps_else_none(cuda: bool, mps: bool | None, expected: str | None) -> None:
    assert gpu_decimate._gpu_device(fake_torch(cuda=cuda, mps=mps)) == expected


def grid_positions(side: int) -> np.ndarray:
    """Positions of a ``LAYERS x side x side`` grid on two depth planes, row-major."""
    rows, cols = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
    layers = [
        np.stack([cols, rows, np.full_like(rows, depth)], -1).reshape(-1, 3)
        for depth in (10, 12)
    ]
    return np.concatenate(layers).astype(np.float32)


def test_a_sharp_grid_passes_the_layout_check() -> None:
    assert gpu_decimate._is_grid(grid_positions(64), 64)


@pytest.mark.parametrize("axis", [1, 2], ids=["rows", "columns"])
def test_reordered_rows_or_columns_fail_the_layout_check(axis: int) -> None:
    side = 64
    grid = grid_positions(side).reshape(gpu_decimate.LAYERS, side, side, 3)
    order = np.random.default_rng(1).permutation(side)
    shuffled = np.take(grid, order, axis=axis).reshape(-1, 3)

    assert not gpu_decimate._is_grid(shuffled, side)


def test_no_gpu_leaves_the_file_and_says_why(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", fake_torch(cuda=False, mps=False))
    vertices = np.zeros(2 * 4 * 4, dtype=[(name, "f4") for name in gpu_decimate.FIELDS])
    ply = tmp_path / "splat.ply"
    PlyData([PlyElement.describe(vertices, "vertex")]).write(str(ply))
    before = ply.read_bytes()

    reason = gpu_decimate.decimate_sharp_ply(ply, 8)

    assert reason is not None and "GPU" in reason
    assert ply.read_bytes() == before


def test_fast_merge_holds_the_inference_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    held: list[bool] = []

    def merge(ply_path: Path, target_count: int) -> str | None:
        held.append(core.PREDICT_LOCK.locked())
        return None

    monkeypatch.setattr(gpu_decimate, "decimate_sharp_ply", merge)

    result = core.decimate_ply(tmp_path / "splat.ply", 8, "fast")

    assert result.ok and result.method_used == "fast"
    assert held == [True]
    assert not core.PREDICT_LOCK.locked()


def test_uniform_fallback_runs_after_the_lock_is_released(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held: list[bool] = []

    def uniform(ply_path: Path, target_count: int, adaptive: bool = False) -> bool:
        held.append(core.PREDICT_LOCK.locked())
        return True

    monkeypatch.setattr(gpu_decimate, "decimate_sharp_ply", lambda path, count: "no GPU")
    monkeypatch.setattr(core, "decimate_ply_splat_transform", uniform)

    result = core.decimate_ply(tmp_path / "splat.ply", 8, "fast")

    assert result.ok and result.method_used == "uniform"
    assert result.fallback_reason == "no GPU"
    assert held == [False]
