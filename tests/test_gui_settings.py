"""The batch window's saved settings (gui_settings.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sharp_local_batch import gui_settings as gs


@pytest.fixture
def settings_file(home: Path) -> Path:
    path = gs.settings_file_path()
    assert path == home / ".sharp_local_batch" / "gui_settings.json"
    return path


def test_defaults_when_no_file(settings_file: Path) -> None:
    assert not settings_file.exists()
    assert gs.load_batch_gui_settings() == gs.default_batch_gui_settings()


def test_default_method_is_uniform_and_a_saved_adaptive_is_kept(settings_file: Path) -> None:
    assert gs.default_batch_gui_settings()["decimation_method"] == "uniform"
    gs.save_batch_gui_settings({**gs.default_batch_gui_settings(), "decimation_method": "adaptive"})
    assert gs.load_batch_gui_settings()["decimation_method"] == "adaptive"


def test_a_saved_skip_setting_from_before_is_ignored(settings_file: Path) -> None:
    # Skip up-to-date PLY was merged into Reprocess all (#64).
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text(json.dumps({"skip_up_to_date": False}), encoding="utf-8")
    loaded = gs.load_batch_gui_settings()
    assert "skip_up_to_date" not in loaded
    assert loaded == gs.default_batch_gui_settings()


def test_save_and_load_round_trip(settings_file: Path) -> None:
    changed = {
        **gs.default_batch_gui_settings(),
        "folder": "/Users/me/Pictures/Trip",
        "recursive": False,
        "limit_splats": True,
        "max_splats": "250000",
        "decimation_method": "fast",
        "mirror": True,
        "output_mirror": "/Volumes/Splats",
    }
    gs.save_batch_gui_settings(changed)
    assert settings_file.is_file()
    on_disk = json.loads(settings_file.read_text(encoding="utf-8"))
    assert on_disk["folder"] == "/Users/me/Pictures/Trip"
    assert on_disk["schema_version"] == 1
    assert gs.load_batch_gui_settings() == changed


def test_save_ignores_unknown_keys(settings_file: Path) -> None:
    gs.save_batch_gui_settings({"folder": "/x", "window_geometry": "800x600"})
    on_disk = json.loads(settings_file.read_text(encoding="utf-8"))
    assert "window_geometry" not in on_disk
    assert set(on_disk) == set(gs.default_batch_gui_settings())


def test_partial_save_keeps_defaults_for_the_rest(settings_file: Path) -> None:
    gs.save_batch_gui_settings({"export_spz": False})
    loaded = gs.load_batch_gui_settings()
    assert loaded == {**gs.default_batch_gui_settings(), "export_spz": False}


def test_back_at_defaults_removes_file(settings_file: Path) -> None:
    gs.save_batch_gui_settings({"force_all": True})
    assert settings_file.is_file()
    gs.save_batch_gui_settings(gs.default_batch_gui_settings())
    assert not settings_file.exists()


@pytest.mark.parametrize(
    "data",
    [
        # Blank strings and whitespace normalize to the defaults.
        {"folder": "   ", "output_mirror": "", "max_splats": ""},
        {"max_splats": " 500000 "},
        # 0/1 count as the default booleans.
        {"recursive": 1, "force_all": 0},
    ],
)
def test_values_equal_to_defaults_remove_file(settings_file: Path, data: dict) -> None:
    gs.save_batch_gui_settings({"force_all": True})
    gs.save_batch_gui_settings(data)
    assert not settings_file.exists()


def test_clear_saved_settings(settings_file: Path) -> None:
    gs.save_batch_gui_settings({"folder": "/x"})
    gs.clear_saved_batch_gui_settings()
    assert not settings_file.exists()
    gs.clear_saved_batch_gui_settings()  # no file: still fine


@pytest.mark.parametrize(
    "content",
    ["{not json", "[1, 2, 3]", '"just a string"', "", b"\xff\xfe\x00bad".decode("latin-1")],
)
def test_unreadable_file_gives_defaults(settings_file: Path, content: str) -> None:
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text(content, encoding="latin-1")
    assert gs.load_batch_gui_settings() == gs.default_batch_gui_settings()


def test_wrong_types_fall_back_per_key(settings_file: Path) -> None:
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text(
        json.dumps(
            {
                "schema_version": 99,
                "recursive": "no",  # string, not a bool: default kept
                "force_all": 1,  # 0/1 accepted as bool
                "export_spz": 0,
                "limit_splats": 2,  # out of range: default kept
                "decimation_method": "best",  # not a method: default kept
                "folder": 42,  # not a string: default kept
                "max_splats": 300000,  # int, not the string the UI stores
                "output_mirror": "/Volumes/Out",
                "unknown": True,
            }
        ),
        encoding="utf-8",
    )
    loaded = gs.load_batch_gui_settings()
    defaults = gs.default_batch_gui_settings()
    assert loaded == {
        **defaults,
        "force_all": True,
        "export_spz": False,
        "output_mirror": "/Volumes/Out",
    }
    assert loaded["schema_version"] == defaults["schema_version"]


def test_allow_network_is_off_by_default_and_saved(settings_file: Path) -> None:
    assert gs.default_batch_gui_settings()["allow_network"] is False
    gs.save_batch_gui_settings({"allow_network": True})
    assert gs.load_batch_gui_settings()["allow_network"] is True
    gs.save_batch_gui_settings({"allow_network": "yes"})  # not a bool: default kept
    assert not settings_file.exists()


def test_spz_version_is_saved(settings_file: Path) -> None:
    assert gs.default_batch_gui_settings()["spz_version"] == 3
    gs.save_batch_gui_settings({"spz_version": 2})
    assert gs.load_batch_gui_settings()["spz_version"] == 2
    gs.save_batch_gui_settings({"spz_version": 3})
    assert not settings_file.exists()  # back at the defaults


@pytest.mark.parametrize("saved", [4, "2", True, None, 2.0])
def test_unknown_spz_version_falls_back_to_the_default(settings_file: Path, saved: object) -> None:
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text(json.dumps({"spz_version": saved, "folder": "/x"}), encoding="utf-8")
    assert gs.load_batch_gui_settings()["spz_version"] == 3


def test_sharp_size_is_saved(settings_file: Path) -> None:
    assert gs.default_batch_gui_settings()["sharp_size"] == 1536
    gs.save_batch_gui_settings({"sharp_size": 2688})
    assert gs.load_batch_gui_settings()["sharp_size"] == 2688
    gs.save_batch_gui_settings({"sharp_size": 1536})
    assert not settings_file.exists()  # back at the defaults


@pytest.mark.parametrize("saved", [2112, "2688", True, None, 2688.0])
def test_unknown_sharp_size_falls_back_to_the_default(settings_file: Path, saved: object) -> None:
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text(json.dumps({"sharp_size": saved, "folder": "/x"}), encoding="utf-8")
    assert gs.load_batch_gui_settings()["sharp_size"] == 1536
