# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Sharp Local wraps Apple's [ml-sharp](https://github.com/apple/ml-sharp) (monocular image to 3D Gaussian splat) behind a Flask web UI, a PySide6/Tk batch GUI and an HTTP splat service other apps can call. Inference runs locally in PyTorch (MPS/CUDA/CPU); the browser only hosts a Three.js/GaussianSplats3D viewer.

## Setup

```bash
./bootstrap.sh          # inits ml-sharp submodule, creates .venv, installs deps
source .venv/bin/activate   # Windows: .\bootstrap.bat, then .venv\Scripts\activate (see docs/windows-setup.md)
python app.py           # web UI at http://127.0.0.1:8765
python -m sharp_local_batch          # batch GUI
python -m sharp_local_batch --cli --folder /path --recursive   # headless
```

SHARP checkpoint (~2.6 GB) must be downloaded explicitly before inference:
`python -m sharp_local_batch --download-model`

## Architecture

- **`app.py`** - Flask app. Serves browser UI (`/`), JSON API (`/api/*`), and the HTTP splat service (`GET /health`, `POST /transform`).
- **`sharp_local_batch/`** - Python package:
  - `core.py` - shared inference logic, PLY I/O, splat-transform decimation, SPZ export via gaussforge. GPU jobs run inside `gpu_turn()`: `PREDICT_LOCK` serializes them, and PyTorch's GPU cache is released when each ends.
  - `sharp_post.py` - faster copies of ml-sharp's `predict_image` and `save_ply` (same output; `eigh` instead of SVD, no per-row Python tuples). Inference calls these, not ml-sharp's.
  - `batch_runner.py` - job scanning and folder watching for the batch tool.
  - `gui_qt.py` / `gui.py` - PySide6 (preferred) and Tk fallback GUIs.
  - `gui_settings.py` - the batch window's saved settings (`~/.sharp_local_batch/gui_settings.json`).
  - `gui_text.py` - wording both batch windows share (the Method menu's labels and tooltip).
  - `model_download.py` - background checkpoint download manager (idle/downloading/ready/error state machine).
  - `logging_config.py` - stderr logging, plus a log file under Application Support / LocalAppData when frozen.
  - `web_launch_dialog.py` - SharpWeb's small window showing the URL.
  - `_version.py` - reads `version.txt`, the single version for web and batch.
  - `__main__.py` - CLI entry (`--cli`, `--download-model`, `--remove-model`).
- **`ml-sharp/`** - git submodule (Apple's inference code). Pinned commit; `bootstrap.sh` syncs it. Dependabot proposes bumps monthly.
- **`static/`** - browser assets: `index.html`, `main.js` (Three.js + GaussianSplats3D viewer), `style.css`.
- **`packaging/`** - PyInstaller specs (`sharp_batch.spec`, `sharp_web.spec`) and their entry scripts, `splat-transform` helper compilation, icons.
- **`vendor/splat-transform/`** - pre-built PlayCanvas `splat-transform` binaries for optional splat count reduction. The version is pinned on purpose; see `docs/DECISIONS.md`.
- **`tests/`** - pytest suite (see Testing).
- **`outputs/`** - generated scenes (UUID dirs with `splat.ply`, `splat.spz`, `meta.json`).

## Key patterns

- Inference never fetches model weights - `get_predictor()` loads from the local torch-hub cache only. Downloads go through `model_download.py`.
- The HTTP splat service (`/health` + `/transform`) is the interface other apps call. `POST /transform` is synchronous (hold connection until done). See `docs/http-api.md`.
- PLY sidecar convention: batch tool writes `.ply` next to each image (or mirrored under `--output-root`), optionally decimates, exports `.spz`, and can remove the `.ply` afterward.
- When frozen (PyInstaller), `_bundle_root()` resolves to `sys._MEIPASS`; outputs go to platform-appropriate user-data dirs instead of `./outputs/`.

## Building standalone apps

```bash
pip install pyinstaller
pyinstaller packaging/sharp_batch.spec   # -> dist/SharpBatch/
pyinstaller packaging/sharp_web.spec     # -> dist/SharpWeb/
# or on macOS:
./compile-binaries-mac.sh
```

Platform details: `docs/mac-setup.md`, `docs/windows-setup.md`.

## Testing

```bash
python -m pip install -r requirements-dev.txt   # pytest on top of requirements.txt
python -m pytest                                # tests/, about a second
```

- The suite needs no SHARP model, GPU, PyTorch or `ml-sharp` submodule; CI (`.github/workflows/tests.yml`, macOS, every PR) installs none of them. Keep it that way: never import `torch` or `sharp` at module level in code the tests reach, and fake them in tests (see `FakeSharp` in `tests/test_app.py`).
- `tests/conftest.py` points `HOME` at a temp folder before anything is imported, so tests never touch the real log file or `~/.sharp_local_batch/`. It also has `write_splat_ply()` for SHARP-shaped PLY files and `FakeModelManager` for route tests.
- `subprocess.run` is faked for `splat-transform`; GaussForge SPZ export runs for real.
- A change to the routes, form parsing, output paths, settings, decimation or the model download state machine comes with tests in the same PR.
- Inference itself is not covered: run the web UI (`python app.py`) or batch CLI on a real photo when touching it.

## Decisions

`docs/DECISIONS.md` records why things are the way they are (no Git LFS for the helpers, explicit model download). Read it before changing what an entry covers. A new entry keeps the Context / Decision / Why bullets and stays near 250 words.

## Style

ASCII hyphens, not em or en dashes, in docs, comments and UI text.
