"""The method and SHARP size menus' labels both batch windows show (#63)."""

from __future__ import annotations

from pathlib import Path

import pytest

from sharp_local_batch import gui_text
from sharp_local_batch.core import (
    DECIMATION_METHODS,
    DEFAULT_DECIMATION_METHOD,
    DEFAULT_SHARP_SIZE,
    SHARP_SIZES,
)


def test_default_method_is_uniform() -> None:
    assert DEFAULT_DECIMATION_METHOD == "uniform"


def test_the_menu_lists_every_method_once_default_first() -> None:
    assert sorted(gui_text.MENU_METHODS) == sorted(DECIMATION_METHODS)
    assert gui_text.MENU_METHODS[0] == DEFAULT_DECIMATION_METHOD


def test_every_method_has_a_label_that_names_it() -> None:
    assert len(gui_text.METHOD_LABELS) == len(gui_text.MENU_METHODS)
    for method, label in zip(gui_text.MENU_METHODS, gui_text.METHOD_LABELS):
        assert label.lower().startswith(method)
        assert "experimental" not in label.lower()


@pytest.mark.parametrize("method", DECIMATION_METHODS)
def test_label_and_method_round_trip(method: str) -> None:
    assert gui_text.method_for_label(gui_text.method_label(method)) == method


def test_unknown_values_fall_back_to_the_default() -> None:
    assert gui_text.method_label("best") == gui_text.method_label(DEFAULT_DECIMATION_METHOD)
    # A label from before #63, as an old Tk setting could hold it.
    assert gui_text.method_for_label("Fast (GPU, experimental)") == DEFAULT_DECIMATION_METHOD


def test_text_uses_ascii_hyphens() -> None:
    texts = [
        *gui_text.METHOD_LABELS,
        gui_text.METHOD_TOOLTIP,
        gui_text.FAST_UNAVAILABLE_NOTE,
        gui_text.SPZ_ONLY_LABEL,
        gui_text.SPZ_ONLY_TOOLTIP,
        *gui_text.SIZE_LABELS,
        gui_text.SIZE_TOOLTIP,
    ]
    for text in texts:
        assert "–" not in text and "—" not in text


def test_the_web_page_shows_the_same_fast_note() -> None:
    page = (Path(__file__).resolve().parent.parent / "static" / "index.html").read_text("utf-8")
    assert gui_text.FAST_UNAVAILABLE_NOTE in page


def test_size_menu_starts_with_the_default_and_names_each_size() -> None:
    assert DEFAULT_SHARP_SIZE == 1536
    assert gui_text.SIZE_LABELS[0].startswith(str(DEFAULT_SHARP_SIZE))
    for size, label in zip(SHARP_SIZES, gui_text.SIZE_LABELS):
        assert label.startswith(str(size))


@pytest.mark.parametrize("size", SHARP_SIZES)
def test_size_label_round_trip(size: int) -> None:
    assert gui_text.size_for_label(gui_text.size_label(size)) == size


def test_unknown_sizes_fall_back_to_the_default() -> None:
    assert gui_text.size_label(4096) == gui_text.size_label(DEFAULT_SHARP_SIZE)
    assert gui_text.size_label("2688") == gui_text.size_label(DEFAULT_SHARP_SIZE)
    assert gui_text.size_for_label("huge") == DEFAULT_SHARP_SIZE
