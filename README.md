# Sharp Local

**Turn a single photo into a 3D scene you can move around in, on your own Mac or Windows PC.**

Sharp Local is an app for [SHARP](https://github.com/apple/ml-sharp), Apple's
research model that predicts a 3D scene from one picture. Apple publishes it as
a command-line tool. Sharp Local adds a page for viewing the results, a window
for converting whole folders, and downloads that need no Python setup.

![A photo turned into a 3D scene in Sharp Local](docs/readme/ui-preview-1.png)

**[Download for Mac or Windows](https://github.com/hkirsman/sharp-local/releases/latest)**
(the Mac apps need Apple silicon)

- **SharpWeb**: add a photo and look around the 3D scene in your browser.
- **SharpBatch**: convert a whole folder of photos.

The first time, the app needs to download Apple's model (about 2.6 GB). After
that, scenes are made on your computer, with no cloud service. They are saved as
3D Gaussian splats (`.ply` files), which other splat viewers can open too.

Apple's model is licensed for non-commercial research only, see
[License](#license). This project is not affiliated with Apple.

## How it works

SHARP runs on your computer in PyTorch, on the GPU when there is one it can use
(Apple silicon or NVIDIA). A small Flask server passes it your photo and serves
the page. The browser only draws the result, with
[Three.js](https://threejs.org/) and
[GaussianSplats3D](https://github.com/mkkellogg/GaussianSplats3D). The page loads
those two from the internet, so viewing needs a connection; your photos are not
sent anywhere.

## Run from source

You need **git** and **Python 3.11+** on your `PATH`. Apple's inference code,
**[ml-sharp](https://github.com/apple/ml-sharp)**, is a **git submodule** at
`./ml-sharp`, pinned to the commit recorded in this repo; the bootstrap script
checks it out.

```bash
git clone https://github.com/hkirsman/sharp-local.git
cd sharp-local
```

**macOS / Linux:**

```bash
./bootstrap.sh
source .venv/bin/activate
```

**Windows** (PowerShell or Command Prompt; Python setup in
[docs/windows-setup.md](docs/windows-setup.md)):

```powershell
.\bootstrap.bat
.venv\Scripts\activate
```

The script syncs `ml-sharp` to the pinned commit, creates `.venv` and installs
everything into it (a virtual environment, because Homebrew Python blocks a
global `pip install`). Run it again after pulling; it is cheap when nothing
changed. The commands below assume the venv is active: activate it in each new
terminal with `source .venv/bin/activate`, or `.venv\Scripts\activate` on
Windows.

`.venv\Scripts\activate` runs `activate.bat` in Command Prompt and
`Activate.ps1` in PowerShell. If PowerShell says running scripts is disabled
on this system, allow local scripts once with
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use Command Prompt.

To set up by hand instead, see [Manual setup](#manual-setup).

## Start the apps

Download the SHARP checkpoint (~2.6 GB) into `~/.cache/torch/hub/checkpoints/`
**before** generating splats (web banner **Download**, batch **SHARP model**
group, or CLI below). Inference never starts a network fetch on its own.

```bash
python -m sharp_local_batch --download-model
# Free disk later:
# python -m sharp_local_batch --remove-model
```

### Web UI (browser)

Manual upload and preview in the browser. From the directory that contains `app.py`:

```bash
python app.py
```

Open **http://127.0.0.1:8765**

### Batch folder tool (`sharp_local_batch`)

**GUI:** uses **PySide6-Essentials** (Qt widgets only; smaller than the full `PySide6` metapackage that also downloads Addons). Falls back to **Tk** if it is missing. **CLI** needs no GUI toolkit.

```bash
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
python -m sharp_local_batch
```

Click **Start server**. The app shows a base URL (default **http://127.0.0.1:8765**). Clients call `GET /health` and `POST /transform` — see [docs/http-api.md](docs/http-api.md). Request and inference progress appear in the batch app **Log** window.

To use the server from another device, such as a phone, tick **Allow other devices on this network** before **Start server**. The app then listens on all network interfaces and shows a second address, **Network address: http://&lt;this computer's address&gt;:8765**. Enter that one on the other device; `127.0.0.1` there means the device itself. macOS may ask once whether to accept incoming connections. The switch is remembered, off by default.

Headless equivalent: `python app.py --host 127.0.0.1 --port 8765` (same endpoints; also serves the browser UI at `/`). With `--host 0.0.0.0` the log also prints the network address.

### SHARP size

**SHARP size** (`--sharp-size 1536|2688`) is the size SHARP squeezes each photo to before it makes the splat. The splat grid is half that size a side, in two layers:

- **1536** (the default, SHARP's own): 1.18 million splats. SHARP's step takes about 8 s for a 12 MP photo on an M4.
- **2688**: 3.61 million splats, finer detail. About 40 s for the same photo.

2688 is larger than the size SHARP was trained at. Sizes in between do not fit how SHARP cuts the photo into tiles. To reduce a 2688 splat, use the **Fast** method: on a 36 GB M4, splat-transform (Uniform and Adaptive) crashed at 19 GB on 3.6 million splats, while Fast took a 12 MP photo to 700,000 splats in about 40 s in all. With **Limit splat count** on, much of the extra detail is removed again. A batch run does not redo photos made at another size: tick **Reprocess all** (`--force-all`) to change them.

### Optional splat count reduction (`splat-transform`)

Optional splat count reduction (`--limit-splats` / **Limit splat count**) uses the PlayCanvas CLI `splat-transform`. **Method** picks how splats are removed. Times are for reducing a SHARP splat to 700,000 on an M4:

- **Uniform** (the default): about 10 s, and it leaves the least for the viewer to draw.
- **Adaptive**: about 18 s. It keeps more large splats, so it leaves fewer small holes but gives the viewer more to draw.
- **Fast**: the quickest by far, about a second, so good for browsing many photos. Up close it shows a grid pattern, and distant detail is softer. It merges neighbouring SHARP splats on the GPU and uses Uniform for files not straight from SHARP or on a computer without an NVIDIA (CUDA) or Apple silicon GPU.

On the CLI: `--decimation-method uniform|adaptive|fast`. Spill files go to a temporary folder, not next to your photos. **Standalone SharpBatch / SharpWeb bundles include a pinned helper** (no Node.js install). From source, helpers live under `vendor/splat-transform/`; rebuild rarely with:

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

![The same 3D scene seen from another angle](docs/readme/ui-preview-2.png)

1. Drop an image (or browse). HEIC is supported if `pillow-heif` is installed (comes with ml-sharp).
2. If the top banner asks for it, **Download** the SHARP model (~2.6 GB) and wait until it shows ready. **Generate** stays disabled until then. Use **Remove** later to free disk space.
3. **Generate** - wait for inference (MPS/CUDA/CPU depending on your machine).
4. Orbit with the mouse; **arrow keys** move through the scene (↑ forward, ↓ back, ←/→ sideways) and **R** resets the view; **Splat size** slider adjusts screen-space scale; **Previous scenes** reloads saved scenes from `outputs/` (each run writes `splat.ply` for the web viewer and, when conversion succeeds, a compressed `splat.spz` for tools that use the [SPZ](https://github.com/nianticlabs/spz) format).

## Manual setup

What the bootstrap scripts do, step by step. Check out the submodule (or clone
with `git clone --recurse-submodules`):

```bash
git submodule update --init ml-sharp
```

Avoid `--depth 1` here unless you know the pinned commit is reachable from the
remote's default tip: a shallow fetch can omit older pins and fail checkout.

Then create the venv and install. macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -U pip
python3 -m pip install -e ./ml-sharp -r requirements.txt
```

Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -U pip
python -m pip install -e ./ml-sharp -r requirements.txt
```

## Tests

The tests under `tests/` run in about a second. They need neither the SHARP
model nor a GPU, PyTorch or the `ml-sharp` submodule: inference is replaced
by small stand-ins that write a tiny splat PLY.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

GitHub Actions runs the same suite on macOS for every pull request
(`.github/workflows/tests.yml`).

## License

Sharp Local's own code is under the [MIT License](LICENSE). These parts keep
their own terms:

- **The SHARP model** you download: Apple's
  [LICENSE_MODEL](https://github.com/apple/ml-sharp/blob/main/LICENSE_MODEL)
  allows it to be used for non-commercial research only. Read it before you
  make splats for anything else.
- **Apple's ml-sharp code** (the `ml-sharp` submodule), and the parts of
  `sharp_local_batch/sharp_post.py` adapted from it: Apple's
  [LICENSE](https://github.com/apple/ml-sharp/blob/main/LICENSE).
- **The `splat-transform` helpers** in `vendor/splat-transform/`: built from
  PlayCanvas's [splat-transform](https://github.com/playcanvas/splat-transform),
  under the MIT License. The license texts of everything inside the helpers are
  in `vendor/splat-transform/licenses/`.

## References

- [ml-sharp](https://github.com/apple/ml-sharp) · [paper](https://arxiv.org/abs/2512.10685)

## Credits

- **UI / idea:** The two-panel layout (upload + preview, generate, local run) and overall workflow were inspired by [**Rob de Winter**](https://www.youtube.com/watch?v=8S57bfQ9w9A)’s walkthrough (“Apple SHARP + custom Three.js interface” on YouTube). This repository is independent community work—not affiliated with Apple, ml-sharp’s authors, or the video creator.
- **3D Gaussian splat preview (browser):** [GaussianSplats3D](https://github.com/mkkellogg/GaussianSplats3D) by Mark Kellogg, consumed as [`@mkkellogg/gaussian-splats-3d@0.4.6`](https://unpkg.com/@mkkellogg/gaussian-splats-3d@0.4.6/) from the [unpkg](https://unpkg.com/) CDN (imported in `static/main.js`). npm listing: [`@mkkellogg/gaussian-splats-3d`](https://www.npmjs.com/package/@mkkellogg/gaussian-splats-3d). See the upstream [license](https://github.com/mkkellogg/GaussianSplats3D/blob/main/LICENSE).
- **WebGL / math (browser):** [Three.js](https://threejs.org/) **r170** (npm `three@0.170.0`) as an ES module, loaded via an import map from unpkg in `static/index.html` (unpkg URLs use that semver, not `three@r170`).
- **Monocular splats (local inference):** [Apple ml-sharp](https://github.com/apple/ml-sharp) and its model weights; use is subject to their [LICENSE](https://github.com/apple/ml-sharp/blob/main/LICENSE) and [LICENSE_MODEL](https://github.com/apple/ml-sharp/blob/main/LICENSE_MODEL).
- **SPZ export (optional sibling file):** [GaussForge](https://github.com/3dgscloud/GaussForge) converts vertex-only PLY to [Niantic SPZ](https://github.com/nianticlabs/spz) (`pip` package `gaussforge`); the in-browser viewer still uses `.ply`.
- **SPZ version:** **Version** next to **Export SPZ** (SharpBatch, SharpWeb) or `--spz-version 2|3` on the CLI. 3 is the default; pick 2 for viewers that read only version 2, such as the Meta Spatial SDK. Version 4, the newest (Niantic's ZSTD-compressed format), is not offered yet. The batch tool treats a `.spz` in the other version as out of date and writes it again: from its PLY when there is one, otherwise from the `.spz` itself, with no new render.

Third-party scripts are fetched from **unpkg** at runtime in development-style setups; for stricter deployments, vendor these files or use your own CDN and integrity checks.
