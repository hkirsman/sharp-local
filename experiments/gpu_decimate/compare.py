"""Render a full SHARP PLY and decimated versions of it, and score them against the full one.

Uses PyStereo's torch renderer (a PyStereo checkout in PYSTEREO_ROOT) (alpha compositing, the rule SHARP was trained
with). Each version is rendered from the photo's camera and from cameras moved
sideways; PSNR is against the full splat's render from the same camera.

Usage: python compare.py full.ply name=decimated.ply ...
"""

from __future__ import annotations

import sys
import time
import types

import numpy as np
import torch
from plyfile import PlyData

sys.modules["cv2"] = types.SimpleNamespace(INTER_CUBIC=2)
sys.path.insert(0, __import__("os").environ["PYSTEREO_ROOT"])
from pystereo_core.stereo import splat_render  # noqa: E402

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
SH_C0 = 0.28209479177387814
EYES_M = tuple(float(e) for e in __import__("os").environ.get("EYES", "0,-0.10,0.10").split(","))


def load(path: str, camera: tuple[float, int, int] | None = None) -> splat_render.SharpScene:
    """``camera`` (f_px, width, height): splat-transform's output drops SHARP's camera elements."""
    ply = PlyData.read(path)
    v = ply["vertex"].data
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(DEV)
    scene = splat_render.SharpScene.__new__(splat_render.SharpScene)
    scene.dev = DEV
    scene.means = t(np.stack([v["x"], v["y"], v["z"]], 1))
    scene.scales = t(np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], 1)))
    scene.colors = t(np.clip(0.5 + SH_C0 * np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1), 0, 1))
    scene.opac = t(1 / (1 + np.exp(-v["opacity"])))
    q = t(np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], 1))
    scene.rot = splat_render._quat_to_rot(torch.nn.functional.normalize(q, dim=-1))
    if camera is None:
        scene.f_px = float(ply["intrinsic"].data["intrinsic"][0])
        scene.width, scene.height = (int(x) for x in ply["image_size"].data["image_size"])
    else:
        scene.f_px, scene.width, scene.height = camera
    scene.cov3 = scene.rot @ torch.diag_embed(scene.scales ** 2) @ scene.rot.transpose(1, 2)
    return scene


def render(scene: splat_render.SharpScene, eye: float) -> tuple[np.ndarray, np.ndarray]:
    rgb, _depth, holes = scene.render(eye, 0.0, mode="alpha")
    return np.clip(rgb, 0, 1), holes > 0


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(1.0 / mse)


def main() -> None:
    full_path, others = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]
    full = load(full_path)
    camera = (full.f_px, full.width, full.height)
    print(f"render {full.width}x{full.height}, f_px {full.f_px:.0f}, device {DEV}")
    ref = {}
    for eye in EYES_M:
        t0 = time.perf_counter()
        ref[eye] = render(full, eye)
        print(f"full splat, eye {eye:+.2f} m: holes {ref[eye][1].mean():.2%} ({time.perf_counter() - t0:.0f}s)")
    del full
    for name, path in others:
        scene = load(path, camera)
        cells = []
        for eye in EYES_M:
            rgb, holes = render(scene, eye)
            cells.append(f"eye {eye:+.2f}: PSNR {psnr(rgb, ref[eye][0]):.2f} dB, holes {holes.mean():.2%}")
            if eye == 0.0:
                out = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
                np.save(f"render-{name}.npy", out)
        print(f"{name:9s} ({len(scene.opac):,}): " + " | ".join(cells))
        del scene


if __name__ == "__main__":
    main()
