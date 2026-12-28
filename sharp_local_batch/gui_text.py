"""Text the batch windows share, so they say the same (#63).

Both windows use the labels. Only the Qt window shows tooltips: the Tk
fallback has none, so the tooltips here are the Qt window's (the web page
carries its own copy of the method tooltip).
"""

from __future__ import annotations

from sharp_local_batch.core import DEFAULT_DECIMATION_METHOD, DEFAULT_SHARP_SIZE, SHARP_SIZES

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

# Shown under the Method menu while Fast is chosen and cannot run. "It can use":
# the usual PyTorch for Windows finds no GPU even with an NVIDIA card in place.
# static/index.html carries its own copy.
FAST_UNAVAILABLE_NOTE = (
    "Fast needs an NVIDIA or Apple silicon GPU. Sharp Local found none it can "
    "use here, so Uniform runs instead."
)

# SHARP's input size. The time is SHARP's own step against 1536, on an M4:
# 40 s instead of 8 s for a 12 MP photo.
_SIZE_LABEL_BY_SIZE = {
    1536: "1536 - standard",
    2688: "2688 - finer, about 5x slower",
}
SIZE_LABELS = tuple(_SIZE_LABEL_BY_SIZE[s] for s in SHARP_SIZES)

SIZE_TOOLTIP = (
    "The size SHARP squeezes each photo to before it makes the splat. A larger "
    "size gives more, smaller splats and finer detail: 1.18 million at 1536, "
    "3.61 million at 2688. SHARP takes about 5 times as long.\n"
    "2688 is larger than the size SHARP was trained at.\n"
    "With Limit splat count on, much of the extra detail is removed again. At "
    "2688, choose the Fast method: Uniform and Adaptive failed to reduce 3.6 "
    "million splats on a 36 GB Mac."
)

# Photos without a PLY still go through SHARP once, so the label speaks only
# of the PLY files that exist.
SPZ_ONLY_LABEL = "Reuse existing PLY files, only convert them to SPZ"
SPZ_ONLY_TOOLTIP = (
    "Turns on Export SPZ. When a PLY already exists, SHARP does not run: the "
    "optional Limit splat count reduces that PLY, then the .spz is written. "
    "When there is no PLY yet, SHARP runs once, then the .spz is written."
)


def size_label(size: object) -> str:
    """The menu label for ``size``; the default size's for an unknown one."""
    if size not in SHARP_SIZES:
        size = DEFAULT_SHARP_SIZE
    return SIZE_LABELS[SHARP_SIZES.index(size)]


def size_for_label(label: str) -> int:
    """The size a menu label stands for; the default size for an unknown one."""
    if label in SIZE_LABELS:
        return SHARP_SIZES[SIZE_LABELS.index(label)]
    return DEFAULT_SHARP_SIZE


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
