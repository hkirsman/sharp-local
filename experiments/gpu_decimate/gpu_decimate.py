"""Prototype: decimate a SHARP splat PLY on the GPU by merging 2x2 grid neighbours.

SHARP writes its Gaussians as [layers, rows, cols] of its internal grid
(ml-sharp src/sharp/models/composer.py flattens [B, N, H, W]), so each
splat's neighbours are known without a spatial search. For every 2x2 block
in each layer we compute the moment-matched merge (mass = opacity x volume),
score how much the merge changes things, and merge the cheapest blocks until
the target count is reached.

Usage: python gpu_decimate.py in.ply out.ply 700000
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch
from plyfile import PlyData, PlyElement

FIELDS = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
          "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    q = torch.nn.functional.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], -1).reshape(*q.shape[:-1], 3, 3)


def mat_to_quat(m: torch.Tensor) -> torch.Tensor:
    """Rotation matrices to (w, x, y, z), the numerically stable branch per row."""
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


def main() -> None:
    src, dst, target = sys.argv[1], sys.argv[2], int(sys.argv[3])
    mode = os.environ.get("OPACITY", "mean")
    if mode not in ("mean", "area", "max"):
        sys.exit(f"OPACITY must be mean, area or max, not {mode!r}")
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.perf_counter()
    ply = PlyData.read(src)
    v = ply["vertex"].data
    n = len(v)
    raw = np.stack([v[f] for f in FIELDS], 1).astype(np.float32)
    t_read = time.perf_counter()

    layers = 2
    side = int(round((n / layers) ** 0.5))
    if layers * side * side != n or side % 2:
        sys.exit(f"not a SHARP grid: {n} splats")
    if not 0 < target < n:
        sys.exit(f"target must be between 1 and {n - 1:,} (the file has {n:,} splats)")
    remove = n - target
    blocks_needed = -(-remove // 3)  # each 2x2 merge removes 3 splats
    total_blocks = layers * (side // 2) ** 2
    if blocks_needed > total_blocks:
        sys.exit(f"target below one level of 2x2 merging ({n - 3 * total_blocks} splats)")

    a = torch.from_numpy(raw).to(dev)
    mu, col = a[:, 0:3], a[:, 3:6]
    alpha = torch.sigmoid(a[:, 6])
    s = torch.exp(a[:, 7:10])
    rot = quat_to_mat(a[:, 10:14])

    # Grid neighbours must be far closer than random pairs, or the layout is not a grid.
    # A merge joins row and column neighbours, so both axes must pass.
    grid_mu = mu.reshape(layers, side, side, 3)
    step = torch.maximum(
        (grid_mu[:, 1:] - grid_mu[:, :-1]).norm(dim=-1).median(),
        (grid_mu[:, :, 1:] - grid_mu[:, :, :-1]).norm(dim=-1).median(),
    )
    gen = torch.Generator().manual_seed(0)
    pick = torch.randint(0, n, (2, 100_000), generator=gen).to(dev)
    spread_random = (mu[pick[0]] - mu[pick[1]]).norm(dim=-1).median()
    if not step < spread_random / 20:
        sys.exit(f"not laid out as a grid (neighbour {step:.4g}, random pair {spread_random:.4g})")

    cov = rot @ torch.diag_embed(s * s) @ rot.transpose(-1, -2)
    # SHARP's splats are flat discs on a surface: weigh and conserve covered area
    # (the two largest axes), not volume, or merged discs turn see-through.
    area = s.prod(-1) / s.min(-1).values
    mass = alpha * area

    def blocks(t: torch.Tensor) -> torch.Tensor:
        h = side // 2
        t = t.reshape(layers, h, 2, h, 2, *t.shape[1:])
        t = t.movedim(3, 2)  # [L, h, h, 2, 2, ...]
        return t.reshape(layers * h * h, 4, *t.shape[5:])

    bm, bmu, bcol, bcov, bs = blocks(mass), blocks(mu), blocks(col), blocks(cov), blocks(s)
    w = bm / bm.sum(1, keepdim=True).clamp_min(1e-12)
    mmu = (w[..., None] * bmu).sum(1)
    d = bmu - mmu[:, None]
    mcov = (w[..., None, None] * (bcov + d[..., :, None] * d[..., None, :])).sum(1)
    mcol = (w[..., None] * bcol).sum(1)

    # Cost: spread of the members against their own size (large across a depth edge),
    # plus how much their colours differ.
    spread = (w * (d * d).sum(-1)).sum(1) / (bs * bs).mean((1, 2)).clamp_min(1e-12)
    colour = (w * ((bcol - mcol[:, None]) ** 2).sum(-1)).sum(1)
    # Colour dominates: on IMG_2970 at 700k, weight 4 scored 28.1 dB, 1000 scored 30.4 dB
    # (compare.py, straight on), and colour alone added holes from the side.
    cost = spread + float(os.environ.get("COLOR_W", "1000")) * colour
    chosen = torch.topk(cost, blocks_needed, largest=False).indices

    # Merged shape from the covariance (eigh on the CPU: not on MPS).
    evals, evecs = torch.linalg.eigh(mcov[chosen].cpu().double())
    evecs[..., :, 2] *= torch.sign(torch.linalg.det(evecs))[..., None]
    ms = evals.clamp_min(1e-20).sqrt().float().to(dev)
    mq = mat_to_quat(evecs.float()).to(dev)
    # Shrink before choosing opacity, so OPACITY=area conserves the final area.
    ms = ms * float(os.environ.get("SHRINK", "1"))
    balpha = blocks(alpha)[chosen]
    if mode == "area":  # covered area conserved, kept below 1
        marea = ms.prod(-1) / ms.min(-1).values
        malpha = (bm[chosen].sum(1) / marea).clamp(1e-4, 0.995)
    elif mode == "mean":
        malpha = (w[chosen] * balpha).sum(1).clamp(1e-4, 0.995)
    else:  # max (checked at the start)
        malpha = balpha.max(1).values.clamp(1e-4, 0.995)

    merged = torch.cat([
        mmu[chosen], mcol[chosen], torch.logit(malpha)[:, None], ms.log(), mq,
    ], 1)
    keep_block = torch.ones(total_blocks, dtype=torch.bool, device=dev)
    keep_block[chosen] = False
    kept = blocks(a)[keep_block].reshape(-1, 14)
    # Each merge removes 3 splats, so this can land up to 2 under the target.
    out = torch.cat([kept, merged], 0)
    if dev.type == "mps":
        torch.mps.synchronize()
    t_gpu = time.perf_counter()

    arr = np.empty(len(out), dtype=[(f, "f4") for f in FIELDS])
    host = out.cpu().numpy()
    for i, f in enumerate(FIELDS):
        arr[f] = host[:, i]
    others = [e for e in ply.elements if e.name != "vertex"]
    PlyData([PlyElement.describe(arr, "vertex"), *others], text=False).write(dst)
    t_end = time.perf_counter()

    print(f"{n:,} -> {len(out):,} splats ({blocks_needed:,} of {total_blocks:,} blocks merged) on {dev}")
    print(f"read {t_read - t0:.2f}s, merge {t_gpu - t_read:.2f}s, write {t_end - t_gpu:.2f}s, total {t_end - t0:.2f}s")
    print(f"grid check: neighbour {step:.4g} vs random pair {spread_random:.4g}")
    a_in = alpha.median().item()
    print(f"opacity median: input {a_in:.3f}, merged {malpha.median().item():.3f}")


if __name__ == "__main__":
    main()
