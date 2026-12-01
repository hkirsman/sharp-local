# Sharp local (ml-sharp tools)

Small local app: upload an image → run [Apple SHARP](https://github.com/apple/ml-sharp) (PyTorch) → view the 3D Gaussian splat in the browser with Three.js and [GaussianSplats3D](https://github.com/mkkellogg/GaussianSplats3D).

Inference is **not** in the browser; only the UI and viewer are.

## Screenshots

**Preview 1**

![Sharp local UI preview](docs/readme/ui-preview-1.png)

**Preview 2**

![Sharp local UI preview (second screenshot)](docs/readme/ui-preview-2.png)

## Upstream: `ml-sharp` (git submodule)

Apple’s inference code is **[ml-sharp](https://github.com/apple/ml-sharp)**, vendored as a **git submodule** at `./ml-sharp` (pinned to the commit recorded in this repo).

Clone **with submodules**:

```bash
git clone --recurse-submodules https://github.com/hkirsman/sharp-local.git
cd sharp-local
```

If you already cloned **without** submodules:

```bash
git submodule update --init ml-sharp
```

`./bootstrap.sh` always runs `git submodule update --init ml-sharp` so the checkout matches the **pinned** commit recorded in this repo (cheap no-op when already in sync).

Avoid `git submodule update --init --depth 1 ml-sharp` unless you know that pinned commit is reachable from the remote’s default tip—a shallow fetch can omit older pins and fail checkout.

## Setup (macOS / Homebrew Python)

Use a virtual environment (PEP 668 blocks global `pip`). From the repo root:

```bash
./bootstrap.sh
```

You need **git** on your `PATH` so the submodule can be initialized.

Manual equivalent (submodule already checked out):

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -U pip
python3 -m pip install -e ./ml-sharp -r requirements.txt
```

## Run

Download the SHARP checkpoint (~2.6 GB) into `~/.cache/torch/hub/checkpoints/`
**before** generating splats (web banner **Download**, batch **SHARP model**
group, or CLI below). Inference never starts a network fetch on its own.

```bash
source .venv/bin/activate
python -m sharp_local_batch --download-model
# Free disk later:
# python -m sharp_local_batch --remove-model
```

### Web UI (browser)

Manual upload and preview in the browser. From the directory that contains `app.py`:

```bash
source .venv/bin/activate
python app.py
```

Open **http://127.0.0.1:8765**

### Batch folder tool (`sharp_local_batch`)

**GUI:** uses **PySide6-Essentials** (Qt widgets only; smaller than the full `PySide6` metapackage that also downloads Addons). Falls back to **Tk** if it is missing. **CLI** needs no GUI toolkit.

```bash
source .venv/bin/activate
python -m sharp_local_batch
python -m sharp_local_batch --download-model
python -m sharp_local_batch --remove-model
python -m sharp_local_batch --cli --folder /path/to/photos --recursive
# PLY under another tree (under ~: path from home, e.g. Pictures/…; else relative to --folder):
python -m sharp_local_batch --cli --folder /path/to/photos --recursive \
  --output-root /path/to/splat_mirror
# macOS system library (PLY must not be written inside the bundle — mirror required):
python -m sharp_local_batch --cli --folder ~/Pictures/Photos\ Library.photoslibrary \
  --recursive --output-root /path/to/splat_mirror
```

### HTTP server (batch window app)

The batch GUI can run a small local HTTP server so other programs can request splats on demand (without using the browser UI):

```bash
source .venv/bin/activate
python -m sharp_local_batch
```

Click **Start server**. The app shows a base URL (default **http://127.0.0.1:8765**). Clients call `GET /health` and `POST /transform` — see [docs/http-api.md](docs/http-api.md). Request and inference progress appear in the batch app **Log** window.

To use the server from another device, such as a phone, tick **Allow other devices on this network** before **Start server**. The app then listens on all network interfaces and shows a second address, **Network address: http://&lt;this computer's address&gt;:8765**. Enter that one on the other device; `127.0.0.1` there means the device itself. macOS may ask once whether to accept incoming connections. The switch is remembered, off by default.

Headless equivalent: `python app.py --host 127.0.0.1 --port 8765` (same endpoints; also serves the browser UI at `/`). With `--host 0.0.0.0` the log also prints the network address.

### Optional splat count reduction (`splat-transform`)

Optional splat count reduction (`--limit-splats` / **Limit splat count**) uses the PlayCanvas CLI `splat-transform`. **Standalone SharpBatch / SharpWeb bundles include a pinned helper** (no Node.js install). From source, helpers live under `vendor/splat-transform/`; rebuild rarely with:

```bash
./packaging/compile-splat-transform.sh
```

(Requires [Bun](https://bun.sh/) and npm.) If the vendor binary is missing, you can still use a global install:

```bash
npm install -g @playcanvas/splat-transform
splat-transform --help
```

On **macOS**, the GUI can enable **Use system Photos library as source folder** — that **replaces** the main folder path (one source per run, not an extra directory); scan/watch use **`~/Pictures/Photos Library.photoslibrary`** while it is on, with mirrored PLY output; pick a **target folder for mirror** outside that bundle. Uncheck it to browse any other folder. Images are collected from **`originals/`** (or older libraries **`Masters/`**) inside the package, not only the bundle root. For the CLI, any **`.photoslibrary`** path passed to **`--folder`** requires **`--output-root`** and uses the same rules.

In the GUI, enable **Mirror PLY output** and pick a **target folder for mirror** (must differ from the source folder). Default remains **next to each image**. For images under your home folder, mirrored PLY paths repeat from home (e.g. **`Pictures/Photos Library.photoslibrary/originals/…`**) instead of only **`originals/…`**; sources outside home still mirror relative to the chosen source root.

**Homebrew Python without `_tkinter`:** use **PySide6-Essentials** from requirements; or `brew install python-tk@3.14` (match your Python minor) and recreate `.venv`; or use `--cli`.

**Standalone builds (PyInstaller):** with the repo venv active and `ml-sharp` present, install PyInstaller (`pip install pyinstaller`), then from the repo root:

- **Batch tool:** `pyinstaller packaging/sharp_batch.spec` → **`dist/SharpBatch/`** (large: PyTorch + Qt). Run `./dist/SharpBatch/SharpBatch` (add `--cli …` for headless).
- **Web UI (Flask):** `pyinstaller packaging/sharp_web.spec` → **`dist/SharpWeb/`**. Run `./dist/SharpWeb/SharpWeb`, then open **http://127.0.0.1:8765**. When frozen, scenes are written under the user data directory (on Windows: `%LOCALAPPDATA%\SharpLocal\outputs\`), not next to the executable.

First launch still needs an explicit SHARP weight download into the user cache
(web **Download**, batch **SHARP model**, or `--download-model`) unless you ship
weights separately. Distribute either bundle by zipping the whole output folder,
including `_internal/`. On macOS you can also run **`./compile-binaries-mac.sh`**
from the repo root after the venv is set up (see `docs/mac-setup.md`). On Windows
run **`compile-binaries-win.bat`** (see `docs/windows-setup.md`). Packaging
trade-offs are recorded in [docs/DECISIONS.md](docs/DECISIONS.md).

## Using the UI

1. Drop an image (or browse). HEIC is supported if `pillow-heif` is installed (comes with ml-sharp).
2. If the top banner asks for it, **Download** the SHARP model (~2.6 GB) and wait until it shows ready. **Generate** stays disabled until then. Use **Remove** later to free disk space.
3. **Generate** - wait for inference (MPS/CUDA/CPU depending on your machine).
4. Orbit with the mouse; **arrow keys** move along the view (↑/→ forward, ↓/← back); **Splat size** slider adjusts screen-space scale; **Previous scenes** reloads saved scenes from `outputs/` (each run writes `splat.ply` for the web viewer and, when conversion succeeds, a compressed `splat.spz` for tools that use the [SPZ](https://github.com/nianticlabs/spz) format).

## Tests

The tests under `tests/` run in about a second. They need neither the SHARP
model nor a GPU, PyTorch or the `ml-sharp` submodule: inference is replaced
by small stand-ins that write a tiny splat PLY.

```bash
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest
```

GitHub Actions runs the same suite on macOS for every pull request
(`.github/workflows/tests.yml`).

## References

- [ml-sharp](https://github.com/apple/ml-sharp) · [paper](https://arxiv.org/abs/2512.10685)

## Credits

- **UI / idea:** The two-panel layout (upload + preview, generate, local run) and overall workflow were inspired by [**Rob de Winter**](https://www.youtube.com/watch?v=8S57bfQ9w9A)’s walkthrough (“Apple SHARP + custom Three.js interface” on YouTube). This repository is independent community work—not affiliated with Apple, ml-sharp’s authors, or the video creator.
- **3D Gaussian splat preview (browser):** [GaussianSplats3D](https://github.com/mkkellogg/GaussianSplats3D) by Mark Kellogg, consumed as [`@mkkellogg/gaussian-splats-3d@0.4.6`](https://unpkg.com/@mkkellogg/gaussian-splats-3d@0.4.6/) from the [unpkg](https://unpkg.com/) CDN (imported in `static/main.js`). npm listing: [`@mkkellogg/gaussian-splats-3d`](https://www.npmjs.com/package/@mkkellogg/gaussian-splats-3d). See the upstream [license](https://github.com/mkkellogg/GaussianSplats3D/blob/main/LICENSE).
- **WebGL / math (browser):** [Three.js](https://threejs.org/) **r170** (npm `three@0.170.0`) as an ES module, loaded via an import map from unpkg in `static/index.html` (unpkg URLs use that semver, not `three@r170`).
- **Monocular splats (local inference):** [Apple ml-sharp](https://github.com/apple/ml-sharp) and its model weights; use is subject to their [LICENSE](https://github.com/apple/ml-sharp/blob/main/LICENSE) and [LICENSE_MODEL](https://github.com/apple/ml-sharp/blob/main/LICENSE_MODEL).
- **SPZ export (optional sibling file):** [GaussForge](https://github.com/3dgscloud/GaussForge) converts vertex-only PLY to [Niantic SPZ](https://github.com/nianticlabs/spz) (`pip` package `gaussforge`); the in-browser viewer still uses `.ply`.

Third-party scripts are fetched from **unpkg** at runtime in development-style setups; for stricter deployments, vendor these files or use your own CDN and integrity checks.
