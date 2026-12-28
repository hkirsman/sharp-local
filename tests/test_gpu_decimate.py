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


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"), [(True, None, True), (False, True, True), (False, False, False)]
)
def test_fast_is_available_only_with_a_gpu(
    monkeypatch: pytest.MonkeyPatch, cuda: bool, mps: bool | None, expected: bool
) -> None:
    monkeypatch.setitem(sys.modules, "torch", fake_torch(cuda=cuda, mps=mps))
    assert gpu_decimate.fast_available() is expected


def test_fast_is_unavailable_without_pytorch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    assert gpu_decimate.fast_available() is False


def test_a_failing_gpu_check_falls_back_to_uniform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken() -> bool:
        raise RuntimeError("driver error")

    torch = fake_torch(cuda=False, mps=False)
    torch.cuda.is_available = broken
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(core, "decimate_ply_splat_transform", lambda *_a, **_k: True)

    assert gpu_decimate.fast_available() is False
    result = core.decimate_ply(tmp_path / "splat.ply", 8, "fast")

    assert result.ok and result.method_used == "uniform"
    assert "driver error" in (result.fallback_reason or "")


def test_no_gpu_leaves_the_file_and_says_why(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", fake_torch(cuda=False, mps=False))
    vertices = np.zeros(2 * 4 * 4, dtype=[(name, "f4") for name in gpu_decimate.FIELDS])
    ply = tmp_path / "splat.ply"
    PlyData([PlyElement.describe(vertices, "vertex")]).write(str(ply))
    before = ply.read_bytes()

    reason = gpu_decimate.decimate_sharp_ply(ply, 8)

    assert reason is not None and "GPU" in reason
    assert ply.read_bytes() == before


@pytest.mark.parametrize(
    "fields",
    [
        [*gpu_decimate.FIELDS, "f_rest_0"],  # spherical harmonics from another tool
        [f for f in gpu_decimate.FIELDS if f != "rot_3"],
    ],
    ids=["extra-property", "missing-property"],
)
def test_other_vertex_properties_leave_the_file_and_say_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fields: list[str]
) -> None:
    monkeypatch.setitem(sys.modules, "torch", fake_torch(cuda=False, mps=True))
    vertices = np.zeros(2 * 4 * 4, dtype=[(name, "f4") for name in fields])
    ply = tmp_path / "splat.ply"
    PlyData([PlyElement.describe(vertices, "vertex")]).write(str(ply))
    before = ply.read_bytes()

    reason = gpu_decimate.decimate_sharp_ply(ply, 8)

    assert reason == "not a SHARP splat PLY (vertex properties differ)"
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


def test_fast_merge_releases_gpu_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    released: list[int] = []
    monkeypatch.setattr(core, "release_gpu_memory", lambda: released.append(1))
    monkeypatch.setattr(gpu_decimate, "decimate_sharp_ply", lambda path, count: None)

    core.decimate_ply(tmp_path / "splat.ply", 8, "fast")

    assert released == [1]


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


# --- successful merges --------------------------------------------------------
# These run the real merge, so they need PyTorch (CI installs none and skips them).
# The GPU choice is replaced with the CPU so they run on any machine.

SIDE = 64  # 2 x 64 x 64 = 8,192 splats; the grid check needs a few dozen per side


def write_grid_ply(path: Path) -> Path:
    """A SHARP-shaped PLY: splat (layer, row, col) at x=col, y=row, z=10 or 12.

    All splats share colour, opacity, size and rotation, so a merged block's
    position must be its members' centre. SHARP's metadata elements ride along.
    """
    xyz = grid_positions(SIDE)
    v = np.zeros(len(xyz), dtype=[(name, "f4") for name in gpu_decimate.FIELDS])
    v["x"], v["y"], v["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    v["f_dc_0"], v["f_dc_1"], v["f_dc_2"] = 0.2, 0.4, 0.6
    v["opacity"] = 2.0
    v["scale_0"] = v["scale_1"] = np.log(0.5)
    v["scale_2"] = np.log(0.05)  # flat discs facing the camera, as SHARP makes
    v["rot_0"] = 1.0
    image_size = np.array([(640,), (480,)], dtype=[("image_size", "u4")])
    PlyData([PlyElement.describe(v, "vertex"), PlyElement.describe(image_size, "image_size")]).write(
        str(path)
    )
    return path


@pytest.fixture
def cpu_merge(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    monkeypatch.setattr(gpu_decimate, "_gpu_device", lambda torch: "cpu")


def merged_ply(path: Path, target: int) -> Any:
    assert gpu_decimate.decimate_sharp_ply(path, target) is None
    return PlyData.read(str(path))


def assert_valid_splats(v: np.ndarray) -> None:
    for name in gpu_decimate.FIELDS:
        assert np.isfinite(v[name]).all(), name
    quat = np.stack([v[f"rot_{i}"] for i in range(4)], 1)
    np.testing.assert_allclose(np.linalg.norm(quat, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(v["f_dc_0"], 0.2, atol=1e-6)
    np.testing.assert_allclose(v["opacity"], 2.0, atol=1e-4)


def covariances(v: np.ndarray) -> np.ndarray:
    """Each splat's covariance, rebuilt from its stored scales and rotation."""
    w, x, y, z = (v[f"rot_{i}"].astype(np.float64) for i in range(4))
    rot = np.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        -1,
    ).reshape(-1, 3, 3)
    scale = np.exp(np.stack([v[f"scale_{i}"] for i in range(3)], 1).astype(np.float64))
    return rot @ (scale[:, :, None] ** 2 * np.eye(3)) @ rot.transpose(0, 2, 1)


def test_merging_every_block_keeps_a_half_size_grid(tmp_path: Path, cpu_merge: None) -> None:
    ply = merged_ply(write_grid_ply(tmp_path / "splat.ply"), (2 * SIDE * SIDE) // 4)
    v = ply["vertex"].data

    assert len(v) == 2 * SIDE * SIDE // 4
    assert_valid_splats(v)
    # Every splat is the centre of one 2x2 block: odd half-steps, on its own layer.
    assert set(np.unique(v["x"] % 2)) == {0.5}
    assert set(np.unique(v["y"] % 2)) == {0.5}
    assert set(np.unique(v["z"])) == {10.0, 12.0}
    # Four discs (0.5 wide, 0.05 thick) at +-0.5 merge into one shape with
    # their spread added: 0.25 + 0.25 across, 0.05 ** 2 deep.
    np.testing.assert_allclose(
        covariances(v), np.broadcast_to(np.diag([0.5, 0.5, 0.0025]), (len(v), 3, 3)), atol=1e-5
    )
    assert ply["image_size"].data.tolist() == [(640,), (480,)]


def test_a_target_below_one_level_merges_twice(tmp_path: Path, cpu_merge: None) -> None:
    v = merged_ply(write_grid_ply(tmp_path / "splat.ply"), 2 * SIDE * SIDE // 16)["vertex"].data

    assert len(v) == 2 * SIDE * SIDE // 16
    assert_valid_splats(v)
    # Two levels: each splat is the centre of a 4x4 block.
    assert set(np.unique(v["x"] % 4)) == {1.5}
    assert set(np.unique(v["y"] % 4)) == {1.5}


@pytest.mark.parametrize("target", [2 * SIDE * SIDE - 1, 8000, 2 * SIDE * SIDE // 4 + 1])
def test_a_partial_merge_lands_at_most_two_under_the_target(
    tmp_path: Path, cpu_merge: None, target: int
) -> None:
    v = merged_ply(write_grid_ply(tmp_path / "splat.ply"), target)["vertex"].data

    assert target - 2 <= len(v) <= target
    assert_valid_splats(v)
    # Untouched splats keep their grid position; merged ones sit at block centres.
    on_grid = (v["x"] % 1 == 0) & (v["y"] % 1 == 0)
    centres = (v["x"] % 2 == 0.5) & (v["y"] % 2 == 0.5)
    assert (on_grid | centres).all()
    assert on_grid.sum() + 4 * centres.sum() == 2 * SIDE * SIDE


def test_a_target_at_the_count_leaves_the_file(tmp_path: Path, cpu_merge: None) -> None:
    ply = write_grid_ply(tmp_path / "splat.ply")
    before = ply.read_bytes()

    assert gpu_decimate.decimate_sharp_ply(ply, 2 * SIDE * SIDE) == "already at or under the target"
    assert ply.read_bytes() == before
