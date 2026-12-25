"""Generate Sharp Local app icons and favicons: the box on a dark tile.

The mark as a vector: packaging/icon.svg (the same box as ``.brand-mark`` in
static/index.html).
Outputs: packaging/sharp-local.icns (macOS), packaging/sharp-local.ico (Windows),
and favicons under static/.

Drawn with Pillow (no Qt, no SVG reader) so builds work headless: when the mark
changes, edit the SVG and the shapes below, then re-run this script (or rebuild).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw

_PACKAGING = Path(__file__).resolve().parent
_REPO = _PACKAGING.parent

# Matches packaging/icon.svg: lines in its viewBox of 40, and its colors.
_BOX_LINES: tuple[tuple[tuple[float, float], ...], ...] = (
    ((20, 8), (30, 14), (30, 26), (20, 32), (10, 26), (10, 14), (20, 8)),
    ((10, 14), (20, 20), (30, 14)),
    ((20, 20), (20, 32)),
)
_BOX_TAPE: tuple[tuple[float, float], ...] = ((15, 11), (25, 17), (25, 23))
_BOX_COLOR = (0xF3, 0xBB, 0x59, 255)
_TILE_COLOR = (0x2A, 0x23, 0x19, 255)

_FAVICON_SIZES: tuple[int, ...] = (16, 32, 48)

# macOS icons keep a clear margin around the tile: 824 of 1024 px.
_MAC_TILE = 824 / 1024

_ICO_SIZES: tuple[int, ...] = (16, 24, 32, 48, 64, 128, 256)

_ICNS_LAYERS: tuple[tuple[str, int], ...] = (
    ("icon_16x16.png", 16),
    ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32),
    ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128),
    ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256),
    ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512),
    ("icon_512x512@2x.png", 1024),
)


def render_icon(size: int, *, tile: float = 1.0) -> Image.Image:
    """Draw the box on its dark tile at ``size`` x ``size``.

    ``tile`` is the share of the width the tile fills. Lines never get thinner
    than 1.3 px, and the smallest sizes leave out the tape, which has no room
    there.
    """
    supersample = 8 if size <= 256 else 4
    full = size * supersample
    side = full * tile
    edge = (full - side) / 2
    img = Image.new("RGBA", (full, full), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        (edge, edge, full - edge - 1, full - edge - 1), radius=side * 0.2, fill=_TILE_COLOR
    )

    scale = side * 0.74 / 24  # the box is 24 units tall
    width = max(1.3 * supersample, side * 0.06)
    lines = _BOX_LINES if size < 32 else (*_BOX_LINES, _BOX_TAPE)
    for line in lines:
        points = [(full / 2 + (x - 20) * scale, full / 2 + (y - 20) * scale) for x, y in line]
        draw.line(points, fill=_BOX_COLOR, width=round(width))
        for x, y in points:  # round joins and ends
            r = width / 2
            draw.ellipse((x - r, y - r, x + r, y + r), fill=_BOX_COLOR)
    return img.resize((size, size), Image.Resampling.BOX)


def write_icns(path: Path) -> None:
    """Write a macOS .icns file (Pillow first, iconutil fallback)."""
    if sys.platform != "darwin":
        raise RuntimeError("write_icns requires macOS")

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Each size is drawn on its own, not scaled down from the largest.
        layers = {size: render_icon(size, tile=_MAC_TILE) for _, size in _ICNS_LAYERS}
        largest = layers.pop(1024)
        largest.save(path, format="ICNS", append_images=list(layers.values()))
        return
    except Exception as exc:
        print(f"Pillow ICNS write failed ({exc}); falling back to iconutil", file=sys.stderr)

    iconset = path.with_suffix(".iconset")
    if iconset.exists():
        shutil.rmtree(iconset)
    iconset.mkdir()
    try:
        for name, layer_size in _ICNS_LAYERS:
            render_icon(layer_size, tile=_MAC_TILE).save(iconset / name, format="PNG")
        subprocess.run(
            ["iconutil", "-c", "icns", str(iconset), "-o", str(path)],
            check=True,
        )
    finally:
        shutil.rmtree(iconset, ignore_errors=True)


def write_ico(path: Path, sizes: Iterable[int] = _ICO_SIZES) -> None:
    """Write a multi-resolution Windows .ico file, each size drawn on its own."""
    icons = [render_icon(size) for size in sorted(sizes)]
    path.parent.mkdir(parents=True, exist_ok=True)
    icons[-1].save(
        path,
        format="ICO",
        sizes=[icon.size for icon in icons],
        append_images=icons[:-1],
    )


def write_favicons(static_dir: Path) -> None:
    """Write small favicons for the Flask web UI."""
    static_dir.mkdir(parents=True, exist_ok=True)
    render_icon(32).save(static_dir / "favicon-32x32.png", format="PNG")
    render_icon(16).save(static_dir / "favicon-16x16.png", format="PNG")
    write_ico(static_dir / "favicon.ico", sizes=_FAVICON_SIZES)


if __name__ == "__main__":
    if sys.platform == "win32":
        ico = _PACKAGING / "sharp-local.ico"
        write_ico(ico)
        print(f"Wrote {ico}")
    elif sys.platform == "darwin":
        icns = _PACKAGING / "sharp-local.icns"
        write_icns(icns)
        print(f"Wrote {icns}")
        ico = _PACKAGING / "sharp-local.ico"
        write_ico(ico)
        print(f"Wrote {ico}")
    else:
        ico = _PACKAGING / "sharp-local.ico"
        write_ico(ico)
        print(f"Wrote {ico}")

    write_favicons(_REPO / "static")
    print(f"Wrote favicons in {_REPO / 'static'}")
