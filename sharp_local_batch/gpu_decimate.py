"""Fast decimation of SHARP splats on the GPU (#46).

SHARP writes its Gaussians as [layers, rows, cols] of its internal grid
(ml-sharp ``composer.py`` flattens ``[B, N, H, W]``), so neighbours are known
without a spatial search. Each 2x2 block of a layer can be merged into one
Gaussian (weighted mean position and colour, moment-matched covariance).

When the target is below one level's floor (count / 4), every block is merged
and the half-resolution grid is merged again, until a selective pass can hit
the target. Only splats in SHARP's layout on a CUDA or MPS GPU qualify:
anything else is refused with a reason, and the caller decimates another way.
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np

LOGGER = logging.getLogger(__name__)

FIELDS = ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
          "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")
LAYERS = 2
# Colour difference dominates which merges show; see experiments/gpu_decimate and #46.
COLOR_WEIGHT = 1000.0


def _quat_to_mat(q):  # noqa: ANN001, ANN202 - torch tensors
    import torch

    q = torch.nn.functional.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], -1).reshape(*q.shape[:-1], 3, 3)


def _mat_to_quat(m):  # noqa: ANN001, ANN202
    import torch

    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    t = m00 + m11 + m22
    cands = torch.stack([
        torch.stack([1 + t, m21 - m12, m02 - m20, m10 - m01], -1),
        torch.stack([m21 - m12, 1 + m00 - m11 - m22, m01 + m10, m02 + m20], -1),
        torch.stack([m02 - m20, m01 + m10, 1 - m00 + m11 - m22, m12 + m21], -1),
        torch.stack([m10 - m01, m02 + m20, m12 + m21, 1 - m00 - m11 + m22], -1),
    ], -2)
    pick = torch.stack([t, m00, m11, m22], -1).argmax(-1)
    q = cands.gather(-2, pick[..., None, None].expand(*pick.shape, 1, 4)).squeeze(-2)
    return torch.nn.functional.normalize(q, dim=-1)


def _merge_level(a, side: int, need: Optional[int]):  # noqa: ANN001, ANN202
    """Merge 2x2 blocks of grid ``a`` (N, F) with side length ``side``.

    ``need`` None merges every block (keeps a half-resolution grid). A positive
    ``need`` merges only that many lowest-cost blocks and returns an unordered
    cloud (last level before write).
    """
    import torch

    n = a.shape[0]
    h = side // 2
    blocks_total = LAYERS * h * h
    mu, col = a[:, 0:3], a[:, 3:6]
    alpha = torch.sigmoid(a[:, 6])
    s = torch.exp(a[:, 7:10])
    rot = _quat_to_mat(a[:, 10:14])
    cov = rot @ torch.diag_embed(s * s) @ rot.transpose(-1, -2)
    area = s.prod(-1) / s.min(-1).values
    mass = alpha * area

    def blocks(t):  # noqa: ANN001, ANN202
        t = t.reshape(LAYERS, h, 2, h, 2, *t.shape[1:]).movedim(3, 2)
        return t.reshape(blocks_total, 4, *t.shape[5:])

    bm, bmu, bcol, bcov, bs, ba = (blocks(x) for x in (mass, mu, col, cov, s, alpha))
    w = bm / bm.sum(1, keepdim=True).clamp_min(1e-12)
    mmu = (w[..., None] * bmu).sum(1)
    d = bmu - mmu[:, None]
    mcov = (w[..., None, None] * (bcov + d[..., :, None] * d[..., None, :])).sum(1)
    mcol = (w[..., None] * bcol).sum(1)

    if need is None:
        chosen = torch.arange(blocks_total, device=a.device)
    else:
        spread = (w * (d * d).sum(-1)).sum(1) / (bs * bs).mean((1, 2)).clamp_min(1e-12)
        colour = (w * ((bcol - mcol[:, None]) ** 2).sum(-1)).sum(1)
        chosen = torch.topk(spread + COLOR_WEIGHT * colour, need, largest=False).indices

    # eigh is not available on MPS, and MPS has no float64.
    evals, evecs = torch.linalg.eigh(mcov[chosen].cpu().double())
    evecs[..., :, 2] *= torch.sign(torch.linalg.det(evecs))[..., None]
    ms = evals.clamp_min(1e-20).sqrt().float().to(a.device)
    mq = _mat_to_quat(evecs.float()).to(a.device)
    malpha = (w[chosen] * ba[chosen]).sum(1).clamp(1e-4, 0.995)
    merged = torch.cat(
        [mmu[chosen], mcol[chosen], torch.logit(malpha)[:, None], ms.log(), mq], 1
    )
    if need is None:
        # Block order is (layer, row, col), which is the next grid's layout.
        return merged
    keep = torch.ones(blocks_total, dtype=torch.bool, device=a.device)
    keep[chosen] = False
    return torch.cat([blocks(a)[keep].reshape(-1, a.shape[1]), merged], 0)


def _is_grid(xyz: np.ndarray, side: int) -> bool:
    """Whether ``xyz`` (``LAYERS * side * side`` positions) is laid out as SHARP's grid.

    A merge joins row and column neighbours, so neighbours along both axes must
    be far closer than random pairs; a file with its rows or columns reordered
    fails here instead of merging unrelated splats.
    """
    grid = xyz.reshape(LAYERS, side, side, 3)
    # Every 8th column / row is enough for a median and keeps this off the critical path.
    cols, rows = grid[:, :, ::8], grid[:, ::8]
    along_rows = np.median(np.linalg.norm(cols[:, 1:] - cols[:, :-1], axis=-1))
    along_cols = np.median(np.linalg.norm(rows[:, :, 1:] - rows[:, :, :-1], axis=-1))
    pick = np.random.default_rng(0).integers(0, len(xyz), (2, 100_000))
    random_pair = np.median(np.linalg.norm(xyz[pick[0]] - xyz[pick[1]], axis=-1))
    return bool(max(along_rows, along_cols) < random_pair / 20)


def _gpu_device(torch) -> Optional[str]:  # noqa: ANN001 - the torch module
    """CUDA first, as ``core.get_predictor`` picks it, then Apple's MPS; None without either."""
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return None


def fast_available() -> bool:
    """Whether Fast has a GPU to run on here; without one Uniform runs instead."""
    try:
        import torch

        return _gpu_device(torch) is not None
    except Exception:  # noqa: BLE001 - a broken PyTorch cannot run Fast either
        LOGGER.warning("Could not check for a GPU", exc_info=True)
        return False


def decimate_sharp_ply(ply_path: Path, target_count: int) -> Optional[str]:
    """Merge ``ply_path`` in place down to about ``target_count`` splats.

    Returns None on success (the count lands up to 2 under the target, since
    each selective merge removes 3), else why the file was left unchanged.
    """
    try:
        import torch
        from plyfile import PlyData, PlyElement

        device = _gpu_device(torch)
    except ImportError as e:
        return f"missing {e.name}"
    except Exception as e:  # noqa: BLE001 - a broken PyTorch or driver: Uniform still works
        LOGGER.warning("Could not check for a GPU", exc_info=True)
        return f"could not check for a GPU: {e}"
    if device is None:
        return "no supported GPU (CUDA or Apple MPS)"
    try:
        # Not memory-mapped: Windows refuses to replace a file that is still mapped.
        ply = PlyData.read(str(ply_path), mmap=False)
        v = ply["vertex"].data
        # The rewrite stores only these fields: anything else (spherical
        # harmonics, normals, ...) means another tool's file, and would be lost.
        if set(v.dtype.names) != set(FIELDS):
            return "not a SHARP splat PLY (vertex properties differ)"
        n = len(v)
        side = int(round((n / LAYERS) ** 0.5))
        if LAYERS * side * side != n or side % 2:
            return f"{n} splats is not SHARP's grid"
        if n <= target_count:
            return "already at or under the target"

        xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
        if not _is_grid(xyz, side):
            return "splats are not laid out as SHARP's grid"

        dev = torch.device(device)
        a = torch.from_numpy(np.stack([v[f] for f in FIELDS], 1).astype(np.float32)).to(dev)

        levels = 0
        while True:
            if side < 2 or side % 2:
                return f"cannot merge further ({a.shape[0]:,} splats left)"
            blocks_total = LAYERS * (side // 2) ** 2
            need = -(-(a.shape[0] - target_count) // 3)
            if need <= 0:
                out = a
                break
            if need <= blocks_total:
                out = _merge_level(a, side, need)
                levels += 1
                break
            # Target is below this level's floor: merge every block, keep the grid.
            a = _merge_level(a, side, None)
            side //= 2
            levels += 1
            LOGGER.info(
                "Fast decimation level %s: %s -> %s splats",
                levels,
                blocks_total * 4,
                a.shape[0],
            )
            if a.shape[0] <= target_count:
                out = a
                break

        out_np = out.cpu().numpy()
        arr = np.empty(len(out_np), dtype=[(f, "f4") for f in FIELDS])
        for i, f in enumerate(FIELDS):
            arr[f] = out_np[:, i]
        others = [e for e in ply.elements if e.name != "vertex"]
        fd, tmp = tempfile.mkstemp(
            prefix=f"._splat_fast_{ply_path.stem}_",
            suffix=".ply",
            dir=str(ply_path.parent),
        )
        os.close(fd)
        try:
            PlyData([PlyElement.describe(arr, "vertex"), *others], text=False).write(tmp)
            Path(tmp).replace(ply_path)
        finally:
            Path(tmp).unlink(missing_ok=True)
        LOGGER.info(
            "Fast decimation wrote %s splats (%s merge level(s))",
            len(arr),
            levels,
        )
        return None
    except Exception as e:  # noqa: BLE001 - any failure falls back to splat-transform
        LOGGER.exception("Fast decimation failed for %s", ply_path)
        return f"failed: {e}"
