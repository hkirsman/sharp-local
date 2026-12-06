"""Text the batch windows share, so they say the same (#63).

Both windows use the labels. Only the Qt window shows tooltips: the Tk
fallback has none, so the tooltips here are the Qt window's (the web page
carries its own copy of the method tooltip).
"""

from __future__ import annotations

from sharp_local_batch.core import DEFAULT_DECIMATION_METHOD

# The menu's order: the default first. DECIMATION_METHODS keeps its own order for
# the command line and the HTTP API.
MENU_METHODS = ("uniform", "adaptive", "fast")

# What each method is for, in MENU_METHODS order. Only what was measured (#63):
# times are for the reduction alone, 1.18M SHARP splats to 700,000 on an M4.
_METHOD_LABEL_BY_NAME = {
    "uniform": "Uniform - recommended",
    "adaptive": "Adaptive - slower, fewer holes",
    "fast": "Fast - quickest, for browsing",
}
METHOD_LABELS = tuple(_METHOD_LABEL_BY_NAME[m] for m in MENU_METHODS)

METHOD_TOOLTIP = (
    "Uniform (the default): reducing to 700,000 splats takes about 10 s on an "
    "M4, and it leaves the least for the viewer to draw.\n"
    "Adaptive: about 18 s. It keeps more large splats, so it leaves fewer small "
    "holes but gives the viewer more to draw.\n"
    "Fast: the quickest by far, about a second, so good for browsing many "
    "photos. Up close it shows a grid pattern, and distant detail is softer. "
    "Needs an NVIDIA or Apple silicon GPU and a file straight from SHARP; "
    "otherwise Uniform runs instead."
)

# Photos without a PLY still go through SHARP once, so the label speaks only
# of the PLY files that exist.
SPZ_ONLY_LABEL = "Reuse existing PLY files, only convert them to SPZ"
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
