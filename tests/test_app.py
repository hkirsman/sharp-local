"""Flask routes in app.py: the HTTP splat service and the web UI's JSON API.

SHARP itself is never loaded: the model manager is a fake, and the routes
that run inference get small stand-ins for the ``sharp`` and ``torch``
modules that write a tiny splat PLY.
"""

from __future__ import annotations

import gzip
import io
import json
import sys
import types
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import app as web_app
from conftest import FakeModelManager, write_splat_ply
from sharp_local_batch import core, gpu_decimate, sharp_post
from sharp_local_batch.core import count_ply_vertices


@pytest.fixture
def manager(monkeypatch: pytest.MonkeyPatch) -> FakeModelManager:
    mgr = FakeModelManager("ready")
    monkeypatch.setattr(web_app, "get_download_manager", lambda: mgr)
    return mgr


@pytest.fixture
def client(manager: FakeModelManager, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(web_app, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.delitem(web_app.app.config, "DEFAULT_LIMIT_SPLATS", raising=False)
    monkeypatch.delitem(web_app.app.config, "DEFAULT_MAX_SPLATS", raising=False)
    monkeypatch.delitem(web_app.app.config, "DEFAULT_SHARP_SIZE", raising=False)
    return web_app.app.test_client()


def _image(name: str = "photo.jpg") -> tuple[io.BytesIO, str]:
    return io.BytesIO(b"not really a jpeg"), name


class FakeSharp:
    """Installs fake ``sharp`` and ``torch`` modules for one test."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, splat_count: int = 40) -> None:
        self.splat_count = splat_count
        self.predict_calls = 0
        self.sizes: list[int] = []

        io_mod = types.ModuleType("sharp.utils.io")
        io_mod.get_supported_image_extensions = lambda: [".jpg", ".jpeg", ".png"]
        io_mod.load_rgb = lambda path: (np.zeros((48, 64, 3), dtype="f4"), None, 50.0)

        def predict_image(
            predictor: Any, image: Any, f_px: float, device: Any, size: int = 1536
        ) -> str:
            self.predict_calls += 1
            self.sizes.append(size)
            return "gaussians"

        monkeypatch.setattr(sharp_post, "predict_image", predict_image)
        monkeypatch.setattr(
            sharp_post,
            "save_ply",
            lambda g, f_px, shape, path: write_splat_ply(Path(path), self.splat_count),
        )

        utils_mod = types.ModuleType("sharp.utils")
        utils_mod.io = io_mod
        sharp_mod = types.ModuleType("sharp")
        sharp_mod.utils = utils_mod

        torch_mod = types.ModuleType("torch")
        torch_mod.device = lambda name: name

        for name, mod in {
            "sharp": sharp_mod,
            "sharp.utils": utils_mod,
            "sharp.utils.io": io_mod,
            "torch": torch_mod,
        }.items():
            monkeypatch.setitem(sys.modules, name, mod)
        monkeypatch.setattr(web_app, "ensure_sharp_imports", lambda: None)
        monkeypatch.setattr(web_app, "get_predictor", lambda: ("predictor", "cpu"))


@pytest.fixture
def fake_sharp(monkeypatch: pytest.MonkeyPatch) -> FakeSharp:
    return FakeSharp(monkeypatch)


def _fake_decimate(calls: list[tuple[Path, int, bool]]):
    """Stands in for splat-transform; records (path, target, adaptive) per call."""

    def decimate(ply_path: Path, target: int, *, adaptive: bool = False) -> bool:
        calls.append((ply_path, target, adaptive))
        write_splat_ply(ply_path, target)
        return True

    return decimate


# --- form parsing -----------------------------------------------------------


@pytest.mark.parametrize(
    ("form", "expected"),
    [
        ({}, (False, None, None)),
        ({"limit_splats": "0"}, (False, None, None)),
        ({"limit_splats": "false", "max_splats": "5"}, (False, None, None)),
        ({"limit_splats": "off"}, (False, None, None)),
        ({"limit_splats": "1", "max_splats": "1"}, (True, 1, None)),
        ({"limit_splats": " TRUE ", "max_splats": " 42 "}, (True, 42, None)),
        ({"limit_splats": "yes", "max_splats": "10000000"}, (True, 10_000_000, None)),
        (
            {"limit_splats": "on"},
            (True, None, "max_splats is required when limit splats is enabled"),
        ),
        (
            {"limit_splats": "on", "max_splats": "  "},
            (True, None, "max_splats is required when limit splats is enabled"),
        ),
        (
            {"limit_splats": "on", "max_splats": "12.5"},
            (True, None, "max_splats must be an integer"),
        ),
        (
            {"limit_splats": "on", "max_splats": "abc"},
            (True, None, "max_splats must be an integer"),
        ),
        (
            {"limit_splats": "on", "max_splats": "0"},
            (True, None, "max_splats must be at least 1"),
        ),
        (
            {"limit_splats": "on", "max_splats": "-5"},
            (True, None, "max_splats must be at least 1"),
        ),
        (
            {"limit_splats": "on", "max_splats": "10000001"},
            (True, None, "max_splats cannot exceed 10,000,000"),
        ),
    ],
)
def test_parse_splat_limit_form(client, form: dict[str, str], expected: tuple) -> None:
    with web_app.app.test_request_context("/transform", method="POST", data=form):
        assert web_app._parse_splat_limit_form() == expected


def test_parse_splat_limit_falls_back_to_batch_window_defaults(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(web_app.app.config, "DEFAULT_LIMIT_SPLATS", True)
    monkeypatch.setitem(web_app.app.config, "DEFAULT_MAX_SPLATS", 250_000)
    with web_app.app.test_request_context("/transform", method="POST", data={}):
        assert web_app._parse_splat_limit_form() == (True, 250_000, None)
    # A client that sends the field explicitly overrides the defaults.
    with web_app.app.test_request_context(
        "/transform", method="POST", data={"limit_splats": "0"}
    ):
        assert web_app._parse_splat_limit_form() == (False, None, None)


@pytest.mark.parametrize("bad_default", [0, -1, "250000", None])
def test_parse_splat_limit_ignores_unusable_defaults(
    client, monkeypatch: pytest.MonkeyPatch, bad_default: Any
) -> None:
    monkeypatch.setitem(web_app.app.config, "DEFAULT_LIMIT_SPLATS", True)
    monkeypatch.setitem(web_app.app.config, "DEFAULT_MAX_SPLATS", bad_default)
    with web_app.app.test_request_context("/transform", method="POST", data={}):
        assert web_app._parse_splat_limit_form() == (False, None, None)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, True), ("", True), ("1", True), ("on", True), ("0", False), ("no", False)],
)
def test_parse_export_spz_form(client, value: str | None, expected: bool) -> None:
    data = {} if value is None else {"export_spz": value}
    with web_app.app.test_request_context("/api/generate", method="POST", data=data):
        assert web_app._parse_export_spz_form() is expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, ("uniform", None)),
        ("", ("uniform", None)),
        ("uniform", ("uniform", None)),
        (" Adaptive ", ("adaptive", None)),
        ("FAST", ("fast", None)),
        ("adapative", ("uniform", "decimate must be uniform, adaptive or fast")),
    ],
)
def test_parse_decimation_method_form(client, value: str | None, expected: tuple) -> None:
    data = {} if value is None else {"decimate": value}
    with web_app.app.test_request_context("/transform", method="POST", data=data):
        assert web_app._parse_decimation_method_form() == expected


@pytest.mark.parametrize(
    ("default", "expected"), [("fast", "fast"), ("adaptive", "adaptive"), ("best", "uniform")]
)
def test_parse_decimation_method_falls_back_to_batch_window_default(
    client, monkeypatch: pytest.MonkeyPatch, default: str, expected: str
) -> None:
    monkeypatch.setitem(web_app.app.config, "DEFAULT_DECIMATION_METHOD", default)
    with web_app.app.test_request_context("/transform", method="POST", data={}):
        assert web_app._parse_decimation_method_form() == (expected, None)
    # A client that sends the field explicitly overrides the default.
    with web_app.app.test_request_context(
        "/transform", method="POST", data={"decimate": "fast"}
    ):
        assert web_app._parse_decimation_method_form() == ("fast", None)


# --- health -----------------------------------------------------------------


def test_health_reports_service_and_model_state(
    client, manager: FakeModelManager, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(web_app, "ML_SHARP_SRC", tmp_path)
    body = client.get("/health").get_json()
    assert body == {
        "ok": True,
        "kind": "splat",
        "name": "sharp-local",
        "version": web_app.SHARP_LOCAL_VERSION,
        "model_ready": True,
        "model_state": "ready",
    }

    manager.state = "downloading"
    monkeypatch.setattr(web_app, "ML_SHARP_SRC", tmp_path / "missing")
    body = client.get("/health").get_json()
    assert body["ok"] is False
    assert body["model_ready"] is False
    assert body["model_state"] == "downloading"


def test_api_health(client, manager: FakeModelManager) -> None:
    manager.state = "idle"
    body = client.get("/api/health").get_json()
    assert body["ok"] is True
    assert body["app"] == "sharp-local-web"
    assert body["model_ready"] is False
    assert body["model_state"] == "idle"


@pytest.mark.parametrize("available", [True, False])
def test_api_health_says_whether_fast_can_run(
    client, manager: FakeModelManager, monkeypatch: pytest.MonkeyPatch, available: bool
) -> None:
    monkeypatch.setattr(web_app, "fast_available", lambda: available)
    assert client.get("/api/health").get_json()["fast_available"] is available


def test_index_has_version_in_title(client) -> None:
    html = client.get("/").get_data(as_text=True)
    version = web_app.SHARP_LOCAL_VERSION
    assert f"<title>Sharp Local web {version}</title>" in html
    assert f'<span class="version">web {version}</span>' in html
    assert "__SHARP_LOCAL_" not in html


# --- model not ready --------------------------------------------------------


@pytest.mark.parametrize(
    ("state", "code"),
    [("idle", "model_not_ready"), ("error", "model_not_ready"), ("downloading", "model_downloading")],
)
@pytest.mark.parametrize("route", ["/transform", "/api/generate"])
def test_inference_routes_answer_503_until_model_ready(
    client, manager: FakeModelManager, route: str, state: str, code: str
) -> None:
    manager.state = state
    # An invalid limit must not mask the 503: the model check comes first.
    resp = client.post(
        route,
        data={"file": _image(), "limit_splats": "on", "max_splats": "0"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 503
    body = resp.get_json()
    assert body["error"] == code
    assert body["model"]["state"] == state


# --- /transform -------------------------------------------------------------


@pytest.mark.parametrize("route", ["/transform", "/api/generate"])
def test_missing_file_field(client, route: str) -> None:
    resp = client.post(route, data={}, content_type="multipart/form-data")
    assert resp.status_code == 400
    assert resp.get_json() == {"error": "Missing file field"}


@pytest.mark.parametrize("route", ["/transform", "/api/generate"])
def test_empty_filename(client, route: str) -> None:
    resp = client.post(
        route, data={"file": (io.BytesIO(b""), "")}, content_type="multipart/form-data"
    )
    assert resp.status_code == 400
    assert resp.get_json() == {"error": "Empty filename"}


def test_transform_rejects_bad_limit(client, fake_sharp: FakeSharp) -> None:
    resp = client.post(
        "/transform",
        data={"file": _image(), "limit_splats": "1", "max_splats": "lots"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert resp.get_json() == {"error": "max_splats must be an integer"}
    assert fake_sharp.predict_calls == 0


def test_transform_rejects_unsupported_image(client, fake_sharp: FakeSharp) -> None:
    resp = client.post(
        "/transform", data={"file": _image("notes.txt")}, content_type="multipart/form-data"
    )
    assert resp.status_code == 400
    assert resp.get_json() == {"error": "Unsupported image type: .txt"}
    assert fake_sharp.predict_calls == 0


def test_transform_503_when_ml_sharp_missing(
    client, fake_sharp: FakeSharp, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing() -> None:
        raise RuntimeError("ml-sharp missing")

    monkeypatch.setattr(web_app, "ensure_sharp_imports", missing)
    resp = client.post("/transform", data={"file": _image()}, content_type="multipart/form-data")
    assert resp.status_code == 503
    assert resp.get_json() == {"error": "Service not ready"}


def test_transform_returns_ply_bytes(client, fake_sharp: FakeSharp, tmp_path: Path) -> None:
    resp = client.post(
        "/transform",
        data={"file": _image("Photo.JPG"), "format": "something-else"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    assert resp.headers["Content-Disposition"] == 'attachment; filename="splat.ply"'
    data = resp.get_data()
    assert int(resp.headers["Content-Length"]) == len(data)
    out = tmp_path / "out.ply"
    out.write_bytes(data)
    assert count_ply_vertices(out) == fake_sharp.splat_count


def test_transform_applies_splat_limit(
    client, fake_sharp: FakeSharp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Path, int, bool]] = []
    # app decimates through core.decimate_ply, which runs splat-transform.
    monkeypatch.setattr(core, "decimate_ply_splat_transform", _fake_decimate(calls))
    resp = client.post(
        "/transform",
        data={"file": _image(), "limit_splats": "1", "max_splats": "10"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    assert [(target, adaptive) for _, target, adaptive in calls] == [(10, False)]
    out = tmp_path / "out.ply"
    out.write_bytes(resp.get_data())
    assert count_ply_vertices(out) == 10


@pytest.mark.parametrize(("method", "adaptive"), [("uniform", False), ("adaptive", True)])
def test_transform_passes_the_method_to_decimate(
    client, fake_sharp: FakeSharp, monkeypatch: pytest.MonkeyPatch, method: str, adaptive: bool
) -> None:
    calls: list[tuple[Path, int, bool]] = []
    monkeypatch.setattr(core, "decimate_ply_splat_transform", _fake_decimate(calls))
    resp = client.post(
        "/transform",
        data={"file": _image(), "limit_splats": "1", "max_splats": "10", "decimate": method},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    assert [(target, flag) for _, target, flag in calls] == [(10, adaptive)]


def test_transform_fast_runs_the_gpu_merge(
    client, fake_sharp: FakeSharp, monkeypatch: pytest.MonkeyPatch
) -> None:
    merged: list[int] = []

    def merge(ply_path: Path, target_count: int) -> None:
        merged.append(target_count)
        write_splat_ply(ply_path, target_count)

    monkeypatch.setattr(gpu_decimate, "decimate_sharp_ply", merge)
    resp = client.post(
        "/transform",
        data={"file": _image(), "limit_splats": "1", "max_splats": "10", "decimate": "fast"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    assert merged == [10]


def test_transform_rejects_unknown_decimate(client, fake_sharp: FakeSharp) -> None:
    resp = client.post(
        "/transform",
        data={"file": _image(), "limit_splats": "1", "max_splats": "10", "decimate": "adapative"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert resp.get_json() == {"error": "decimate must be uniform, adaptive or fast"}
    assert fake_sharp.predict_calls == 0


def test_transform_skips_limit_when_already_small(
    client, fake_sharp: FakeSharp, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Path, int, bool]] = []
    monkeypatch.setattr(core, "decimate_ply_splat_transform", _fake_decimate(calls))
    resp = client.post(
        "/transform",
        data={"file": _image(), "limit_splats": "1", "max_splats": "1000"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    assert calls == []


def _spz_version(data: bytes) -> int:
    """Version field of an SPZ file's header (magic, then version, little-endian)."""
    header = gzip.decompress(data)[:8]
    assert header[:4] == b"NGSP"
    return int.from_bytes(header[4:8], "little")


def test_transform_spz(client, fake_sharp: FakeSharp) -> None:
    """Real GaussForge conversion of a PLY that carries SHARP's extra elements."""
    resp = client.post(
        "/transform",
        data={"file": _image(), "format": "SPZ"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    assert resp.headers["Content-Disposition"] == 'attachment; filename="splat.spz"'
    assert resp.get_data()[:2] == b"\x1f\x8b"  # SPZ is gzip-wrapped
    assert _spz_version(resp.get_data()) == 3


def test_transform_spz_version_2(client, fake_sharp: FakeSharp) -> None:
    resp = client.post(
        "/transform",
        data={"file": _image(), "format": "spz", "spz_version": "2"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    assert resp.headers["Content-Disposition"] == 'attachment; filename="splat.spz"'
    assert _spz_version(resp.get_data()) == 2


def test_transform_releases_gpu_memory_after_inference(
    client, fake_sharp: FakeSharp, monkeypatch: pytest.MonkeyPatch
) -> None:
    released: list[int] = []
    monkeypatch.setattr(core, "release_gpu_memory", lambda: released.append(fake_sharp.predict_calls))
    resp = client.post(
        "/transform", data={"file": _image()}, content_type="multipart/form-data"
    )
    assert resp.status_code == 200
    assert released == [1]


@pytest.mark.parametrize("value", ["4", "1", "two", "2.0"])
def test_transform_rejects_unknown_spz_version(
    client, fake_sharp: FakeSharp, value: str
) -> None:
    resp = client.post(
        "/transform",
        data={"file": _image(), "format": "spz", "spz_version": value},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert resp.get_json() == {"error": "spz_version must be 2 or 3"}
    assert fake_sharp.predict_calls == 0


def test_transform_spz_falls_back_to_ply(
    client, fake_sharp: FakeSharp, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(web_app, "export_ply_to_spz", lambda ply, spz, version: False)
    resp = client.post(
        "/transform", data={"file": _image(), "format": "spz"}, content_type="multipart/form-data"
    )
    assert resp.status_code == 200
    assert resp.headers["Content-Disposition"] == 'attachment; filename="splat.ply"'
    assert resp.get_data().startswith(b"ply\n")


def test_transform_inference_failure_is_500(
    client, fake_sharp: FakeSharp, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_args: Any) -> None:
        raise RuntimeError("out of memory")

    monkeypatch.setattr(sharp_post, "predict_image", boom)
    resp = client.post("/transform", data={"file": _image()}, content_type="multipart/form-data")
    assert resp.status_code == 500
    assert "Inference failed" in resp.get_json()["error"]


# --- /api/generate and scenes -----------------------------------------------


def test_generate_writes_scene_and_lists_it(
    client, fake_sharp: FakeSharp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Path, int, bool]] = []
    monkeypatch.setattr(core, "decimate_ply_splat_transform", _fake_decimate(calls))
    resp = client.post(
        "/api/generate",
        data={
            "file": _image("garden.png"),
            "limit_splats": "on",
            "max_splats": "25",
            "export_spz": "0",
        },
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    body = resp.get_json()
    scene_id = body["id"]
    assert body["label"] == "garden.png"
    assert body["splat_count"] == 25
    assert body["splat_count_full"] == fake_sharp.splat_count
    assert body["splat_limit_applied"] is True
    assert "spz_url" not in body

    scene_dir = tmp_path / "outputs" / scene_id
    meta = json.loads((scene_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["original_name"] == "garden.png"
    assert (meta["width"], meta["height"]) == (64, 48)
    assert meta["has_spz"] is False

    scenes = client.get("/api/scenes").get_json()
    assert [s["id"] for s in scenes] == [scene_id]
    assert scenes[0]["label"] == "garden.png"

    ply = client.get(body["ply_url"])
    assert ply.status_code == 200
    assert ply.get_data().startswith(b"ply\n")


def test_generate_writes_the_asked_spz_version(
    client, fake_sharp: FakeSharp, tmp_path: Path
) -> None:
    resp = client.post(
        "/api/generate",
        data={"file": _image(), "export_spz": "1", "spz_version": "2"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    body = resp.get_json()
    spz = client.get(body["spz_url"])
    assert _spz_version(spz.get_data()) == 2
    meta = json.loads((tmp_path / "outputs" / body["id"] / "meta.json").read_text(encoding="utf-8"))
    assert meta["spz_version"] == 2


def test_generate_rejects_unknown_spz_version_without_creating_scene(
    client, fake_sharp: FakeSharp, tmp_path: Path
) -> None:
    resp = client.post(
        "/api/generate",
        data={"file": _image(), "export_spz": "1", "spz_version": "4"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert resp.get_json() == {"error": "spz_version must be 2 or 3"}
    outputs = tmp_path / "outputs"
    assert not outputs.exists() or not any(outputs.iterdir())


def test_generate_rejects_bad_limit_without_creating_scene(
    client, fake_sharp: FakeSharp, tmp_path: Path
) -> None:
    resp = client.post(
        "/api/generate",
        data={"file": _image(), "limit_splats": "on", "max_splats": "0"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert resp.get_json() == {"error": "max_splats must be at least 1"}
    outputs = tmp_path / "outputs"
    assert not outputs.exists() or not any(outputs.iterdir())


def test_generate_passes_adaptive_to_decimate(
    client, fake_sharp: FakeSharp, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Path, int, bool]] = []
    monkeypatch.setattr(core, "decimate_ply_splat_transform", _fake_decimate(calls))
    resp = client.post(
        "/api/generate",
        data={
            "file": _image(),
            "limit_splats": "on",
            "max_splats": "25",
            "decimate": "adaptive",
            "export_spz": "0",
        },
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    assert [(target, adaptive) for _, target, adaptive in calls] == [(25, True)]


def test_generate_rejects_unknown_decimate_without_creating_scene(
    client, fake_sharp: FakeSharp, tmp_path: Path
) -> None:
    resp = client.post(
        "/api/generate",
        data={"file": _image(), "limit_splats": "on", "max_splats": "25", "decimate": "best"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert resp.get_json() == {"error": "decimate must be uniform, adaptive or fast"}
    outputs = tmp_path / "outputs"
    assert not outputs.exists() or not any(outputs.iterdir())


def test_generate_inference_failure_removes_scene(
    client, fake_sharp: FakeSharp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_args: Any) -> None:
        raise RuntimeError("out of memory")

    monkeypatch.setattr(sharp_post, "predict_image", boom)
    resp = client.post("/api/generate", data={"file": _image()}, content_type="multipart/form-data")
    assert resp.status_code == 500
    assert list((tmp_path / "outputs").iterdir()) == []


def test_list_scenes_skips_unrelated_folders(client, tmp_path: Path) -> None:
    outputs = tmp_path / "outputs"
    good = str(uuid.uuid4())
    write_splat_ply(outputs / good / "splat.ply", 3)
    (outputs / good / "meta.json").write_text("{not json", encoding="utf-8")
    write_splat_ply(outputs / "not-a-uuid" / "splat.ply", 3)
    (outputs / str(uuid.uuid4())).mkdir()  # no splat.ply

    scenes = client.get("/api/scenes").get_json()
    # Without a readable meta.json the label is the id's start plus an ellipsis.
    assert scenes == [{"id": good, "label": good[:8] + "\u2026", "original_name": ""}]


@pytest.mark.parametrize("name", ["splat.ply", "splat.spz"])
def test_scene_file_routes_validate_ids(client, name: str) -> None:
    assert client.get(f"/api/scenes/not-a-uuid/{name}").status_code == 400
    assert client.get(f"/api/scenes/{uuid.uuid4()}/{name}").status_code == 404


def test_model_delete_conflict_is_409(client, manager: FakeModelManager) -> None:
    def refuse() -> dict[str, Any]:
        raise RuntimeError("Cannot delete SHARP model while inference is running")

    manager.delete_checkpoint = refuse  # type: ignore[attr-defined]
    resp = client.post("/api/model/delete")
    assert resp.status_code == 409
    assert resp.get_json() == {"error": "Cannot delete SHARP model while inference is running"}


# --- SHARP size -------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, (1536, None)),
        ("", (1536, None)),
        ("1536", (1536, None)),
        (" 2688 ", (2688, None)),
        ("2112", (1536, "sharp_size must be 1536 or 2688")),
        ("big", (1536, "sharp_size must be 1536 or 2688")),
    ],
)
def test_parse_sharp_size_form(client, value: str | None, expected: tuple) -> None:
    data = {} if value is None else {"sharp_size": value}
    with web_app.app.test_request_context("/transform", method="POST", data=data):
        assert web_app._parse_sharp_size_form() == expected


@pytest.mark.parametrize(("default", "expected"), [(2688, 2688), (2112, 1536), (1000, 1536), ("2688", 1536)])
def test_parse_sharp_size_falls_back_to_batch_window_default(
    client, monkeypatch: pytest.MonkeyPatch, default: object, expected: int
) -> None:
    monkeypatch.setitem(web_app.app.config, "DEFAULT_SHARP_SIZE", default)
    with web_app.app.test_request_context("/transform", method="POST", data={}):
        assert web_app._parse_sharp_size_form() == (expected, None)
    with web_app.app.test_request_context("/transform", method="POST", data={"sharp_size": "1536"}):
        assert web_app._parse_sharp_size_form() == (1536, None)


def test_transform_runs_sharp_at_the_asked_size(client, fake_sharp: FakeSharp) -> None:
    resp = client.post(
        "/transform",
        data={"file": _image(), "sharp_size": "2688"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    assert fake_sharp.sizes == [2688]


def test_transform_without_a_size_runs_at_1536(client, fake_sharp: FakeSharp) -> None:
    resp = client.post("/transform", data={"file": _image()}, content_type="multipart/form-data")
    assert resp.status_code == 200
    assert fake_sharp.sizes == [1536]


def test_transform_rejects_unknown_size(client, fake_sharp: FakeSharp) -> None:
    resp = client.post(
        "/transform",
        data={"file": _image(), "sharp_size": "4096"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert resp.get_json() == {"error": "sharp_size must be 1536 or 2688"}
    assert fake_sharp.predict_calls == 0


def test_generate_records_the_size_in_meta_payload_and_scene_list(
    client, fake_sharp: FakeSharp, tmp_path: Path
) -> None:
    resp = client.post(
        "/api/generate",
        data={"file": _image(), "sharp_size": "2688", "export_spz": "0"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["sharp_size"] == 2688
    assert fake_sharp.sizes == [2688]
    meta = json.loads((tmp_path / "outputs" / body["id"] / "meta.json").read_text())
    assert meta["sharp_size"] == 2688
    scenes = client.get("/api/scenes").get_json()
    assert [s.get("sharp_size") for s in scenes] == [2688]


def test_generate_rejects_unknown_size_without_creating_scene(
    client, fake_sharp: FakeSharp, tmp_path: Path
) -> None:
    resp = client.post(
        "/api/generate",
        data={"file": _image(), "sharp_size": "1024"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert resp.get_json() == {"error": "sharp_size must be 1536 or 2688"}
    assert fake_sharp.predict_calls == 0
    outputs = tmp_path / "outputs"
    assert not outputs.exists() or not any(outputs.iterdir())
