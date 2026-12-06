"""Text the Qt and Tk batch windows share, so both say the same (#63)."""

from __future__ import annotations

from sharp_local_batch.core import DEFAULT_DECIMATION_METHOD

# The menu's order, smoothest to quickest, the default first. DECIMATION_METHODS
# keeps its own order for the command line and the HTTP API.
MENU_METHODS = ("adaptive", "uniform", "fast")

# What each method is for, in MENU_METHODS order; each reads against the one
# above it. Times are for the reduction alone, 1.18M SHARP splats to 700,000
# on an M4 (#46).
_METHOD_LABEL_BY_NAME = {
    "adaptive": "Adaptive - smoothest",
    "uniform": "Uniform - faster",
    "fast": "Fast - quickest, for browsing",
}
METHOD_LABELS = tuple(_METHOD_LABEL_BY_NAME[m] for m in MENU_METHODS)

METHOD_TOOLTIP = (
    "Adaptive (the default): the smoothest to move around in. The slowest: "
    "reducing to 700,000 splats takes about 18 s on an M4.\n"
    "Uniform: looks the same as Adaptive and takes about 10 s, but may be "
    "less smooth to move around in.\n"
    "Fast: the quickest by far, under a second, so good for browsing many "
    "photos. Up close it shows a grid pattern, and distant detail is softer. "
    "Needs an NVIDIA or Apple silicon GPU and a file straight from SHARP; "
    "otherwise Uniform runs instead."
)

SPZ_ONLY_LABEL = "Only convert existing PLY files (no new splats)"
SPZ_ONLY_TOOLTIP = (
    "Turns on Export SPZ. When a PLY already exists, SHARP does not run: the "
    "optional Limit splat count reduces that PLY, then the .spz is written. "
    "When there is no PLY yet, SHARP runs once, then the .spz is written."
)


def method_label(method: str) -> str:
    """The menu label for ``method``; the default method's for an unknown one."""
    if method not in MENU_METHODS:
        method = DEFAULT_DECIMATION_METHOD
    return METHOD_LABELS[MENU_METHODS.index(method)]


def method_for_label(label: str) -> str:
    """The method a menu label stands for; the default method for an unknown one."""
    if label in METHOD_LABELS:
        return MENU_METHODS[METHOD_LABELS.index(label)]
    return DEFAULT_DECIMATION_METHOD
