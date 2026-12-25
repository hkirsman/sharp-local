# Windows development setup

Developer instructions for building Sharp Local standalone `.exe` bundles on Windows (batch tool and optional web UI). To run from source without PyInstaller, see the main [README](../README.md).

## Prerequisites

### Git

Download from <https://git-scm.com/download/win> and run the installer (defaults are fine).

### Python 3.13 (recommended) or 3.11 (fallback)

Download from <https://www.python.org/downloads/>.

Use the latest Python 3.13 installer on Windows.

If package install issues occur in your environment, use Python 3.11 instead.

**Important:** on the first installer screen, check **"Add python.exe to PATH"** before clicking Install.

> After installing both, close and reopen your terminal so the new `PATH` entries take effect.

## Clone and install

Open **PowerShell** (or Command Prompt) and run:

```powershell
git clone https://github.com/hkirsman/sharp-local.git
cd sharp-local

.\bootstrap.bat
.venv\Scripts\activate
```

`bootstrap.bat` checks out the `ml-sharp` submodule, creates `.venv` and
installs the dependencies into it. The steps it runs are in the README under
**Manual setup**.

`.venv\Scripts\activate` runs `activate.bat` in Command Prompt and
`Activate.ps1` in PowerShell. Windows blocks PowerShell scripts by default; if
PowerShell says running scripts is disabled on this system, run this once and
activate again (or use Command Prompt):

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## Build both `.exe` bundles (shortcut)

From the repo root in **Command Prompt**, or by double‑clicking in Explorer:

`compile-binaries-win.bat`

This creates `.venv` if missing, installs project dependencies and PyInstaller,
generates icons from `packaging\icon.svg`, then runs
`packaging\sharp_batch.spec` and `packaging\sharp_web.spec`. No PowerShell
`activate` step is required. For unattended use (no `pause` at the end), run
`compile-binaries-win.bat nopause`.

Requires the vendored Windows `splat-transform` helper
(`vendor\splat-transform\splat-transform-*-windows-x64.exe`). Rebuild helpers
on a Mac (or any machine with Bun) via `packaging/compile-splat-transform.sh`
when bumping the pin - that step is not part of every Windows app build.

App icon: `packaging\icon.svg`. `packaging\brand_icon.py` draws the same shapes;
after editing the SVG, update them there and run `python packaging\brand_icon.py`
(or just rebuild).

## Build standalone batch `.exe`

```powershell
.\.venv\Scripts\python -m pip install pyinstaller
.\.venv\Scripts\pyinstaller packaging/sharp_batch.spec
```

Output: `dist\SharpBatch\SharpBatch.exe` (with `_internal\` beside it).

Run it directly or pass CLI flags:

```powershell
dist\SharpBatch\SharpBatch.exe
dist\SharpBatch\SharpBatch.exe --cli --folder C:\photos --recursive
```

To distribute, zip the entire `dist\SharpBatch\` folder (including `_internal`) — recipients unzip the whole folder and run `SharpBatch.exe` (no Python or Git needed on their machine).

## Build standalone web UI `.exe`

Same venv and dependencies as above, then:

```powershell
.\.venv\Scripts\pyinstaller packaging/sharp_web.spec
```

Output: `dist\SharpWeb\SharpWeb.exe`. Run it - a small window shows the URL
(and can open the browser). Use **http://127.0.0.1:8765**. For server-only /
scripting use `--headless`.

When frozen, generated scenes are stored under `%LOCALAPPDATA%\SharpLocal\outputs\` (not next to the `.exe`). Zip `dist\SharpWeb\` the same way as the batch bundle (include `_internal`).

## Notes

- Download the SHARP model checkpoint (~2.6 GB) explicitly before generating
  (web **Download**, batch **SHARP model**, or
  `python -m sharp_local_batch --download-model`). Weights land in
  `%LOCALAPPDATA%\torch\hub\checkpoints\`. Inference never starts a network
  fetch. Use **Remove** / `--remove-model` to free disk space.
- Default PyTorch includes CPU support, which works fine. For GPU acceleration with an NVIDIA card, see <https://pytorch.org/get-started/locally/> to install the CUDA-enabled version instead.
- The standalone bundles are large (PyTorch; the batch build also includes Qt). This is expected.
- If command discovery differs between terminals (for example Cursor terminal vs external PowerShell), run tools with explicit paths like `.\.venv\Scripts\python ...` and `.\.venv\Scripts\pyinstaller ...`.
- For automated CI builds, see the GitHub Actions example in the main [README](../README.md).
