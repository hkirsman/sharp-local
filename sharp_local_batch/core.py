"""Shared SHARP inference, PLY sidecar output, and splat-transform decimation."""

from __future__ import annotations

import functools
import gzip
import io
import logging
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


def _bundle_root() -> Path:
    """Repo root in dev; PyInstaller extract dir when frozen (see packaging/sharp_batch.spec)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent.parent


REPO_ROOT = _bundle_root()
ML_SHARP_SRC = REPO_ROOT / "ml-sharp" / "src"

if ML_SHARP_SRC.is_dir():
    sys.path.insert(0, str(ML_SHARP_SRC))

LOGGER = logging.getLogger(__name__)

if not ML_SHARP_SRC.is_dir():
    LOGGER.warning(
        "ml-sharp not found at %s — run: git submodule update --init ml-sharp",
        ML_SHARP_SRC.parent,
    )

PREDICT_LOCK = threading.Lock()
_predictor: Any = None
_device: Optional[str] = None


def ensure_sharp_imports() -> None:
    if not ML_SHARP_SRC.is_dir():
        raise RuntimeError(
            f"ml-sharp missing at {ML_SHARP_SRC}. From the repo root run: "
            "git submodule update --init ml-sharp or ./bootstrap.sh (see README)."
        )
    import sharp  # noqa: F401


def predictor_loaded() -> bool:
    return _predictor is not None


def inference_device() -> Optional[str]:
    return _device


def release_gpu_memory() -> None:
    """Hand PyTorch's cached GPU buffers back to the system; a loaded model stays.

    After an inference PyTorch keeps its working buffers for reuse: about 10 GB
    on top of SHARP's weights on Apple silicon. Kept while the server sits idle,
    macOS swaps them out when memory runs short, and the next request first
    reads them back in (#54). Does nothing when PyTorch was never imported.
    """
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        LOGGER.debug("Could not release GPU memory", exc_info=True)


@contextmanager
def gpu_turn() -> Iterator[None]:
    """One GPU job at a time (``PREDICT_LOCK``), its GPU memory released when it ends."""
    with PREDICT_LOCK:
        try:
            yield
        finally:
            release_gpu_memory()


def unload_predictor() -> None:
    """Drop the in-memory predictor so checkpoint files can be deleted."""
    global _predictor, _device
    _predictor = None
    _device = None
    release_gpu_memory()


def get_predictor() -> tuple[Any, str]:
    """Load SHARP from the local torch-hub cache only (never downloads)."""
    global _predictor, _device
    ensure_sharp_imports()
    if _predictor is not None and _device is not None:
        return _predictor, _device

    import torch
    from sharp.models import PredictorParams, create_predictor

    from sharp_local_batch.model_download import (
        ModelNotReadyError,
        checkpoint_cache_path,
        get_download_manager,
    )

    mgr = get_download_manager()
    if not mgr.is_ready():
        raise ModelNotReadyError(
            "SHARP model not downloaded. Use Download in the UI or "
            "`python -m sharp_local_batch --download-model`."
        )

    ckpt = checkpoint_cache_path()
    if not ckpt.is_file():
        raise ModelNotReadyError("SHARP model checkpoint missing from cache")

    if torch.cuda.is_available():
        _device = "cuda"
    elif torch.mps.is_available():
        _device = "mps"
    else:
        _device = "cpu"

    LOGGER.info("Loading SHARP checkpoint from %s on %s", ckpt, _device)
    state_dict = torch.load(ckpt, map_location="cpu", weights_only=True)
    predictor = create_predictor(PredictorParams())
    predictor.load_state_dict(state_dict)
    predictor.eval()
    predictor.to(_device)
    _predictor = predictor
    return _predictor, _device


def format_elapsed_for_log(seconds: float, *, decimals: int = 2) -> str:
    """Wall duration for log lines: ``33.20s``, ``11m 24.83s``, ``1h 0m 5.00s``."""
    s = max(0.0, float(seconds))
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec_rem = round(s - h * 3600 - m * 60, decimals)
    while sec_rem >= 60:
        sec_rem -= 60.0
        m += 1
    while m >= 60:
        m -= 60
        h += 1
    frag = f"{sec_rem:.{decimals}f}"
    if h == 0 and m == 0:
        return f"{frag}s"
    if h:
        return f"{h}h {m}m {frag}s"
    return f"{m}m {frag}s"


def count_ply_vertices(ply_path: Path) -> int:
    """Vertex count from the PLY ASCII header only (no full file decode)."""
    vertex_count: Optional[int] = None
    with ply_path.open("r", encoding="ascii", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line == "end_header":
                break
            parts = line.split()
            if len(parts) == 3 and parts[0] == "element" and parts[1] == "vertex":
                try:
                    vertex_count = int(parts[2])
                except ValueError:
                    pass
    if vertex_count is None:
        raise ValueError(
            f"PLY header missing valid 'element vertex N' before end_header: {ply_path}"
        )
    return vertex_count


def _splat_transform_vendor_dir() -> Path:
    """Directory with versioned splat-transform helpers (frozen or from source)."""
    return REPO_ROOT / "vendor" / "splat-transform"


def _splat_transform_platform_names() -> List[str]:
    """Candidate filename globs for the current OS/arch (preferred order)."""
    if sys.platform == "darwin":
        # Apple Silicon first; Intel optional if someone vendors it later.
        machine = os.uname().machine.lower() if hasattr(os, "uname") else ""
        if machine in ("arm64", "aarch64"):
            return [
                "splat-transform-*-darwin-arm64",
                "splat-transform-*-darwin-x64",
            ]
        return [
            "splat-transform-*-darwin-x64",
            "splat-transform-*-darwin-arm64",
        ]
    if sys.platform == "win32":
        return ["splat-transform-*-windows-x64.exe"]
    return []


def resolve_splat_transform_exe() -> Optional[Path]:
    """Bundled helper (MEIPASS / vendor/) first, then ``splat-transform`` on PATH."""
    patterns = _splat_transform_platform_names()
    search_roots: List[Path] = []
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        search_roots.append(Path(sys._MEIPASS))
    search_roots.append(_splat_transform_vendor_dir())

    for root in search_roots:
        if not root.is_dir():
            continue
        matches: List[Path] = []
        for pattern in patterns:
            matches.extend(sorted(root.glob(pattern), reverse=True))
        for candidate in matches:
            if candidate.is_file():
                return candidate.resolve()

    which = shutil.which("splat-transform")
    if which:
        return Path(which).resolve()
    return None


def decimate_ply_splat_transform(
    ply_path: Path,
    target_count: int,
    timeout_sec: int = 7200,
    *,
    adaptive: bool = False,
) -> bool:
    """Decimate PLY in place via PlayCanvas splat-transform CLI.

    Uniform (``--decimate``) removes splats at the same rate everywhere;
    ``adaptive`` (``--decimate-adaptive``) removes more where little detail is
    lost, which suits mixed-scale scenes such as a subject against sky.
    """
    exe_path = resolve_splat_transform_exe()
    if not exe_path:
        LOGGER.warning(
            "splat-transform not found (bundled helper or PATH); "
            "rebuild with packaging/compile-splat-transform.sh"
        )
        return False
    if sys.platform != "win32" and not os.access(exe_path, os.X_OK):
        # A checkout can lose the executable bit: the vendored helper was once
        # committed without it, and running it then fails with Permission denied.
        try:
            exe_path.chmod(exe_path.stat().st_mode | 0o111)
        except OSError as e:
            LOGGER.warning("splat-transform is not executable (%s): %s", exe_path, e)
            return False
    exe = str(exe_path)
    tmp_fd, tmp_name = tempfile.mkstemp(
        prefix=f"._splat_decimated_{ply_path.stem}_",
        suffix=".ply",
        dir=str(ply_path.parent),
    )
    os.close(tmp_fd)
    tmp_out = Path(tmp_name)
    scratch: Optional[str] = None
    try:
        tmp_out.unlink(missing_ok=True)
        # Spill files default to the output's directory, which is beside the user's
        # photos or in the mirror folder; keep them in a temporary one instead.
        scratch = tempfile.mkdtemp(prefix="sharp-decimate-")
        # Bundled helper stubs webgpu; -g cpu selects the CPU decimate path.
        # Its worker threads load a worker.mjs that the compiled helper does not
        # carry. On Windows they restarted forever and Uniform never finished;
        # with 0 workers it does the work itself.
        cmd = [
            exe,
            "-g",
            "cpu",
            "--max-workers",
            "0",
            "--scratch-dir",
            scratch,
            str(ply_path),
            "--decimate-adaptive" if adaptive else "--decimate",
            str(target_count),
            str(tmp_out),
        ]
        run_kwargs: Dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": timeout_sec,
        }
        if sys.platform == "win32":
            # Avoid a console flash from the GUI app.
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            if creationflags:
                run_kwargs["creationflags"] = creationflags
        r = subprocess.run(cmd, **run_kwargs)
        if r.returncode != 0:
            err = (r.stderr or r.stdout or "").strip()
            LOGGER.warning(
                "splat-transform failed (exit %s): %s",
                r.returncode,
                err[:2000] if err else "(no output)",
            )
            tmp_out.unlink(missing_ok=True)
            return False
        if not tmp_out.is_file():
            LOGGER.warning("splat-transform produced no output file")
            return False
        tmp_out.replace(ply_path)
        return True
    except subprocess.TimeoutExpired:
        LOGGER.warning("splat-transform timed out after %s s", timeout_sec)
        tmp_out.unlink(missing_ok=True)
        return False
    except OSError as e:
        LOGGER.warning("splat-transform output handling failed: %s", e)
        tmp_out.unlink(missing_ok=True)
        return False
    finally:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)


# SHARP's input size: the photo is squeezed to this square before the network,
# and the splat grid is half of it a side, in two layers. 1536 is ml-sharp's own
# (1.18M splats); 2688 gives 3.61M, finer but about 5x slower, and larger than
# the size SHARP was trained at. Sizes in between do not split into SHARP's
# tiles (sharp_post.SIZE_STEP); the next one, 3840, is too slow to offer.
SHARP_SIZES = (1536, 2688)
DEFAULT_SHARP_SIZE = 1536

DECIMATION_METHODS = ("uniform", "adaptive", "fast")

# Uniform: at 700k on six photos it was ~8 s quicker than Adaptive (M4) and its
# splats covered 9-31% less screen, so it is lighter to draw too (#63).
DEFAULT_DECIMATION_METHOD = "uniform"


@dataclass(frozen=True)
class DecimateResult:
    """Outcome of :func:`decimate_ply` for logging and HTTP meta."""

    ok: bool
    method_used: str
    fallback_reason: Optional[str] = None

    def note(self) -> str:
        """Short phrase for batch / HTTP logs (empty when nothing ran)."""
        if not self.ok and not self.fallback_reason:
            return ""
        if self.fallback_reason:
            return f"{self.method_used}; Fast skipped: {self.fallback_reason}"
        return self.method_used


def decimate_ply(
    ply_path: Path, target_count: int, method: str = DEFAULT_DECIMATION_METHOD
) -> DecimateResult:
    """Decimate PLY in place with ``method`` (one of :data:`DECIMATION_METHODS`).

    ``fast`` merges SHARP's splat grid on the GPU; when the file is not laid out
    as that grid or the merge fails, uniform runs instead.
    """
    if method == "fast":
        from sharp_local_batch.gpu_decimate import decimate_sharp_ply

        # The merge runs on the GPU, and the web server answers requests in
        # threads: take turns with inference like every other GPU job.
        with gpu_turn():
            reason = decimate_sharp_ply(ply_path, target_count)
        if reason is None:
            return DecimateResult(ok=True, method_used="fast")
        LOGGER.warning("Fast decimation not used (%s); using uniform", reason)
        ok = decimate_ply_splat_transform(ply_path, target_count, adaptive=False)
        return DecimateResult(ok=ok, method_used="uniform", fallback_reason=reason)
    ok = decimate_ply_splat_transform(
        ply_path, target_count, adaptive=method == "adaptive"
    )
    used = "adaptive" if method == "adaptive" else "uniform"
    return DecimateResult(ok=ok, method_used=used if ok else method)


SPZ_VERSIONS = (2, 3)
"""SPZ format versions this app writes: the gzip ones. 3 is GaussForge's default;
2 is for readers that reject newer files, such as the Meta Spatial SDK. GaussForge
0.6.0 can also write version 4 (a plain header, then ZSTD streams), which
``spz_version_of`` does not read yet."""

DEFAULT_SPZ_VERSION = 3

_SPZ_MAGIC = 0x5053474E  # "NGSP", little-endian, first in the gzipped header
_SPZ_HAS_EXTENSIONS = 0x2  # header flag: extension data follows the splats
# Per colour channel, by SH degree. Degree 4 came with version 3 (Niantic's own
# loader rejects it below that), but the layout is the same either way.
_SPZ_SH_COEFFS = {0: 0, 1: 3, 2: 8, 3: 15, 4: 24}


def _spz_payload_size(version: int, points: int, sh_degree: int) -> int:
    """Uncompressed size of a version 2 or 3 SPZ without extensions: the 16-byte
    header, then per splat 24-bit positions (9 bytes), alpha (1), colour (3),
    scale (3), rotation (3 in version 2, 4 in version 3) and one byte per SH
    coefficient."""
    rotation = 3 if version == 2 else 4
    per_point = 9 + 1 + 3 + 3 + rotation + 3 * _SPZ_SH_COEFFS[sh_degree]
    return 16 + points * per_point


def spz_version_of(spz_path: Path) -> Optional[int]:
    """The format version an ``.spz`` file was written in, or ``None`` when it is
    not a whole, readable SPZ file.

    An SPZ file is gzip. Its 16-byte header holds the magic number, the version and
    the splat count (little-endian 32-bit), then the SH degree, fractional bits,
    flags and a reserved byte. For versions 2 and 3 the gzip trailer's length must
    match the size that header promises, so a truncated file reads as ``None``.
    The whole stream is not inflated: a batch scan reads every sidecar.
    """
    try:
        with gzip.open(spz_path, "rb") as f:
            head = f.read(16)
        with open(spz_path, "rb") as f:
            f.seek(-4, os.SEEK_END)
            (inflated_size,) = struct.unpack("<I", f.read(4))
    except (OSError, EOFError, struct.error):
        return None
    if len(head) < 16:
        return None
    magic, version, points, sh_degree, _bits, flags, _reserved = struct.unpack("<IIIBBBB", head)
    if magic != _SPZ_MAGIC:
        return None
    if version not in SPZ_VERSIONS or flags & _SPZ_HAS_EXTENSIONS:
        # Another layout: its size cannot be checked here, but its version is
        # still what decides whether it gets written again.
        return version
    if sh_degree not in _SPZ_SH_COEFFS:
        return None
    expected = _spz_payload_size(version, points, sh_degree) % 2**32  # gzip keeps it mod 2^32
    return version if inflated_size == expected else None


def export_ply_to_spz(
    ply_path: Path, spz_path: Path, spz_version: int = DEFAULT_SPZ_VERSION
) -> bool:
    """Write Niantic .spz from a SHARP splat PLY (vertex-only PLY for GaussForge).

    ``spz_version`` is one of ``SPZ_VERSIONS``; the versions differ only in how
    rotations are packed. Returns ``True`` on success.  Logs a warning and returns ``False`` when
    ``gaussforge`` / ``plyfile`` is not importable or conversion fails.
    """
    try:
        import gaussforge
        from plyfile import PlyData, PlyElement
    except ImportError:
        LOGGER.warning(
            "gaussforge or plyfile not importable; run: pip install gaussforge plyfile"
        )
        return False
    try:
        plydata = PlyData.read(str(ply_path))
        vertex_el = plydata["vertex"]
        minimal = PlyData([PlyElement.describe(vertex_el.data, "vertex")])
        buf = io.BytesIO()
        minimal.write(buf)
        result = gaussforge.GaussForge().convert(
            buf.getvalue(), "ply", "spz", spz_version=spz_version
        )
        if "error" in result:
            LOGGER.warning("SPZ conversion failed: %s", result.get("error"))
            return False
        raw = result["data"]
        spz_path.parent.mkdir(parents=True, exist_ok=True)
        spz_path.write_bytes(raw if isinstance(raw, (bytes, bytearray)) else bytes(raw))
        return True
    except Exception:
        LOGGER.exception("SPZ export failed for %s", ply_path)
        return False


def rewrite_spz_version(spz_path: Path, spz_version: int) -> bool:
    """Rewrite ``spz_path`` in place in ``spz_version``, from the SPZ itself.

    For a sidecar whose PLY was removed after export: switching versions then
    takes a moment instead of a new SHARP run. Returns ``True`` on success; on
    failure the file is left as it was.
    """
    # GaussForge answers a file it cannot read with an empty splat, not an error.
    if spz_version_of(spz_path) is None:
        LOGGER.warning("Not an SPZ file, left as it is: %s", spz_path)
        return False
    try:
        import gaussforge
    except ImportError:
        LOGGER.warning("gaussforge not importable; run: pip install gaussforge")
        return False
    tmp = spz_path.with_suffix(".spz.tmp")
    try:
        result = gaussforge.GaussForge().convert(
            spz_path.read_bytes(), "spz", "spz", spz_version=spz_version
        )
        if "error" in result:
            LOGGER.warning("SPZ version change failed: %s", result.get("error"))
            return False
        raw = result["data"]
        tmp.write_bytes(raw if isinstance(raw, (bytes, bytearray)) else bytes(raw))
        if spz_version_of(tmp) != spz_version:
            LOGGER.warning("SPZ version change wrote another version for %s", spz_path)
            tmp.unlink(missing_ok=True)
            return False
        tmp.replace(spz_path)
        return True
    except Exception:
        tmp.unlink(missing_ok=True)
        LOGGER.exception("SPZ version change failed for %s", spz_path)
        return False


def try_remove_ply_after_spz(
    ply_path: Path,
    spz_path: Optional[Path],
    *,
    remove_requested: bool,
) -> tuple[bool, Optional[str]]:
    """Delete ``ply_path`` after a successful SPZ export when ``remove_requested``.

    Returns ``(removed, note)`` where *note* is a short user-facing reason if
    removal was requested but the PLY was left on disk; otherwise ``None``.
    """
    if not remove_requested or spz_path is None:
        return False, None
    if not spz_path.is_file():
        return False, "PLY kept (.spz missing after export)"
    try:
        ply_path.unlink()
        return True, None
    except OSError as e:
        LOGGER.warning("Could not remove PLY after SPZ: %s", e)
        return False, f"PLY kept (could not remove: {e})"


@functools.lru_cache(maxsize=1)
def supported_image_suffixes() -> frozenset[str]:
    ensure_sharp_imports()
    from sharp.utils import io as sharp_io

    return frozenset(ext.lower() for ext in sharp_io.get_supported_image_extensions())


def is_supported_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in supported_image_suffixes()


def list_image_paths(root: Path, recursive: bool) -> list[Path]:
    allowed = supported_image_suffixes()
    out: list[Path] = []
    if recursive:
        try:
            root_r = root.resolve()
        except OSError:
            root_r = root
        if not root_r.is_dir():
            return []
        # followlinks=True matches pathlib.rglob: descend symlinked dirs (Photos may use
        # them). Rare symlink cycles are acceptable for typical library trees.
        for dirpath, dirnames, filenames in os.walk(
            root_r, topdown=True, followlinks=True
        ):
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            base = Path(dirpath)
            for name in filenames:
                if name.startswith("."):
                    continue
                p = base / name
                try:
                    if (
                        p.is_file()
                        and p.suffix.lower() in allowed
                        and not _path_is_skipped(p)
                    ):
                        out.append(p)
                except OSError:
                    continue
    else:
        for p in root.iterdir():
            if p.is_file() and p.suffix.lower() in allowed and not _path_is_skipped(p):
                out.append(p)
    out.sort(key=lambda x: str(x).lower())
    return out


def _path_is_skipped(path: Path) -> bool:
    return any(part.startswith(".") for part in path.parts)


def sidecar_ply_path(image_path: Path) -> Path:
    return image_path.with_suffix(".ply")


def default_macos_photos_library_path() -> Path:
    """Default Apple Photos library bundle path (macOS)."""
    return Path.home() / "Pictures" / "Photos Library.photoslibrary"


def is_photos_library_bundle(path: Path) -> bool:
    """True if ``path`` is a ``.photoslibrary`` package (do not write PLY inside)."""
    try:
        p = path.resolve()
        return p.is_dir() and p.suffix.lower() == ".photoslibrary"
    except OSError:
        return False


def effective_batch_scan_root(library_or_folder: Path) -> Path:
    """Directory to enumerate for images.

    Apple Photos stores downloadable originals under ``originals/`` (and older
    libraries may use ``Masters/``) inside the ``.photoslibrary`` bundle.
    Scanning the bundle root alone often misses those files.
    """
    try:
        p = library_or_folder.resolve()
    except OSError:
        return library_or_folder
    if not is_photos_library_bundle(p):
        return p
    originals = p / "originals"
    if originals.is_dir():
        return originals
    masters = p / "Masters"
    if masters.is_dir():
        return masters
    return p


PHOTOS_LIBRARY_MIRROR_HELP = (
    "A Photos Library.photoslibrary bundle cannot store PLY files next to originals. "
    "Enable mirror output and choose a target folder for mirror outside that package."
)


def mirrored_ply_path(image_path: Path, input_root: Path, output_root: Path) -> Path:
    """PLY path under ``output_root`` mirroring a relative path under the home folder.

    When the image resolves under the user's home directory (e.g.
    ``~/Pictures/Photos Library.photoslibrary/originals/…``), the mirror
    layout is ``<output_root>/Pictures/Photos Library.photoslibrary/originals/…``
    so the tree is unambiguous and not only ``originals/…``. Otherwise the
    path is relative to ``input_root`` (unchanged behavior for paths outside
    home, e.g. external volumes).
    """
    img = image_path.resolve()
    out_r = output_root.resolve()
    input_r = input_root.resolve()
    try:
        home_r: Optional[Path] = Path.home().resolve()
    except (OSError, RuntimeError):
        home_r = None
    if home_r is not None:
        try:
            return (out_r / img.relative_to(home_r)).with_suffix(".ply")
        except ValueError:
            pass
    try:
        rel = img.relative_to(input_r)
    except ValueError as exc:
        raise ValueError(
            f"Cannot mirror PLY path for {img}: not under "
            f"home ({home_r}) or input root {input_r}"
        ) from exc
    return (out_r / rel).with_suffix(".ply")


def output_ply_path_for_job(
    image_path: Path,
    *,
    mirror_output_root: Optional[Path],
    mirror_input_root: Optional[Path],
) -> Path:
    """Sidecar next to the image, or mirrored under ``mirror_output_root`` when set."""
    img = image_path.resolve()
    if mirror_output_root is None:
        return sidecar_ply_path(img)
    if mirror_input_root is None:
        raise ValueError("mirror_input_root is required when mirror_output_root is set")
    return mirrored_ply_path(img, mirror_input_root, mirror_output_root)


def needs_ply_refresh(
    image_path: Path,
    ply_path: Optional[Path] = None,
    *,
    require_spz: bool = False,
    spz_version: int = DEFAULT_SPZ_VERSION,
) -> bool:
    """True if the PLY (and optionally the .spz sidecar) needs (re)generating.

    An ``.spz`` in another version than ``spz_version`` needs regenerating too."""
    ply = sidecar_ply_path(image_path) if ply_path is None else ply_path
    if not ply.is_file():
        # PLY missing — but if SPZ exists and is current vs the image,
        # the work was already done (PLY was removed after SPZ export).
        if require_spz and is_spz_current_for_image(ply, image_path, spz_version):
            return False
        return True
    try:
        if image_path.stat().st_mtime > ply.stat().st_mtime:
            return True
    except OSError:
        return True
    if require_spz and needs_spz_refresh(ply, spz_version):
        return True
    return False


def needs_spz_refresh(ply_path: Path, spz_version: int = DEFAULT_SPZ_VERSION) -> bool:
    """True when ``ply_path`` exists and the ``.spz`` sidecar is missing or stale.

    Stale means the SPZ file is older than the PLY (e.g. PLY was regenerated), or
    in another version than ``spz_version``.
    """
    if not ply_path.is_file():
        return False
    spz_path = ply_path.with_suffix(".spz")
    if not spz_path.is_file():
        return True
    try:
        if spz_path.stat().st_mtime < ply_path.stat().st_mtime:
            return True
    except OSError:
        return True
    return spz_version_of(spz_path) != spz_version


def is_spz_current_for_image(
    ply_path: Path, image_path: Path, spz_version: int = DEFAULT_SPZ_VERSION
) -> bool:
    """True when ``ply_path`` has an ``.spz`` sidecar current vs ``image_path``,
    in version ``spz_version``."""
    spz_path = ply_path.with_suffix(".spz")
    if not spz_path.is_file():
        return False
    try:
        if spz_path.stat().st_mtime < image_path.stat().st_mtime:
            return False
    except OSError:
        return False
    return spz_version_of(spz_path) == spz_version


@dataclass
class PlySidecarResult:
    ok: bool
    image_path: Path
    ply_path: Path
    message: str
    splat_count: Optional[int] = None
    splat_count_full: Optional[int] = None
    limit_applied: bool = False
    decimate_error: Optional[str] = None
    skipped: bool = False
    spz_path: Optional[Path] = None
    spz_error: Optional[str] = None
    ply_removed: bool = False
    elapsed_seconds: Optional[float] = None


def process_image_to_sidecar_ply(
    image_path: Path,
    *,
    limit_splats: bool = False,
    max_splats: Optional[int] = None,
    decimation_method: str = DEFAULT_DECIMATION_METHOD,
    sharp_size: int = DEFAULT_SHARP_SIZE,
    ply_output_path: Optional[Path] = None,
    export_spz: bool = True,
    remove_ply_after_spz: bool = True,
    spz_version: int = DEFAULT_SPZ_VERSION,
) -> PlySidecarResult:
    """Run SHARP on ``image_path`` and write PLY beside it or at ``ply_output_path``; optional decimate + SPZ.

    ``sharp_size`` is SHARP's input size, one of :data:`SHARP_SIZES`."""
    image_path = image_path.resolve()
    ply_path = sidecar_ply_path(image_path) if ply_output_path is None else ply_output_path.resolve()

    if not is_supported_image(image_path):
        return PlySidecarResult(
            ok=False,
            image_path=image_path,
            ply_path=ply_path,
            message=f"Unsupported or missing image: {image_path}",
        )

    if limit_splats and max_splats is not None:
        if max_splats < 1:
            return PlySidecarResult(
                ok=False,
                image_path=image_path,
                ply_path=ply_path,
                message="max_splats must be at least 1",
            )

    if sharp_size not in SHARP_SIZES:
        return PlySidecarResult(
            ok=False,
            image_path=image_path,
            ply_path=ply_path,
            message=f"SHARP size must be one of {', '.join(map(str, SHARP_SIZES))}",
        )

    ensure_sharp_imports()
    from sharp.utils import io as sharp_io

    from sharp_local_batch.sharp_post import predict_image, save_ply

    import torch

    try:
        ply_path.parent.mkdir(parents=True, exist_ok=True)
        with gpu_turn():
            predictor, device_str = get_predictor()
            image, _, f_px = sharp_io.load_rgb(image_path)
            height, width = int(image.shape[0]), int(image.shape[1])
            device = torch.device(device_str)
            gaussians = predict_image(predictor, image, f_px, device, sharp_size)
            save_ply(gaussians, f_px, (height, width), ply_path)
    except Exception as e:
        LOGGER.exception("Inference failed for %s", image_path)
        try:
            ply_path.unlink(missing_ok=True)
        except OSError:
            pass
        return PlySidecarResult(
            ok=False,
            image_path=image_path,
            ply_path=ply_path,
            message=str(e),
        )

    splat_count_full = count_ply_vertices(ply_path)
    splat_count = splat_count_full
    limit_applied = False
    decimate_error: Optional[str] = None

    decimate_note = ""
    if limit_splats and max_splats is not None and splat_count_full > max_splats:
        dres = decimate_ply(ply_path, max_splats, decimation_method)
        if dres.ok:
            splat_count = count_ply_vertices(ply_path)
            limit_applied = splat_count < splat_count_full
            decimate_note = dres.note()
        else:
            decimate_error = (
                "Decimation failed or splat-transform helper missing"
            )
            if dres.fallback_reason:
                decimate_error += f" (Fast skipped: {dres.fallback_reason})"

    spz_path: Optional[Path] = None
    spz_error: Optional[str] = None
    if export_spz:
        spz_target = ply_path.with_suffix(".spz")
        if export_ply_to_spz(ply_path, spz_target, spz_version):
            spz_path = spz_target
        else:
            spz_error = "SPZ export failed (gaussforge missing or conversion error)"

    msg = f"OK - {splat_count:,} splats"
    if limit_applied and splat_count_full > splat_count:
        msg += f" (from {splat_count_full:,}"
        if decimate_note:
            msg += f" via {decimate_note}"
        msg += ")"
    elif decimate_note:
        msg += f" ({decimate_note})"
    if decimate_error:
        msg += f"; {decimate_error}"
    if spz_path:
        msg += f"; SPZ v{spz_version} exported"
    elif spz_error:
        msg += f"; {spz_error}"

    ply_removed = False
    if remove_ply_after_spz and export_spz and spz_path is not None:
        ply_removed, note = try_remove_ply_after_spz(
            ply_path, spz_path, remove_requested=True
        )
        if note:
            msg += f"; {note}"
        elif ply_removed:
            msg += "; PLY removed (only .spz kept)"

    return PlySidecarResult(
        ok=True,
        image_path=image_path,
        ply_path=ply_path,
        message=msg,
        splat_count=splat_count,
        splat_count_full=splat_count_full,
        limit_applied=limit_applied,
        decimate_error=decimate_error,
        spz_path=spz_path,
        spz_error=spz_error,
        ply_removed=ply_removed,
    )


def _skip_if_spz_current(
    image_path: Path, ply_path: Path, spz_version: int = DEFAULT_SPZ_VERSION
) -> Optional[PlySidecarResult]:
    """Return a skipped result if a current .spz exists for a missing PLY, else None."""
    if not is_spz_current_for_image(ply_path, image_path, spz_version):
        return None
    return PlySidecarResult(
        ok=True,
        image_path=image_path,
        ply_path=ply_path,
        message="Skipped (SPZ up to date, PLY previously removed)",
        skipped=True,
        spz_path=ply_path.with_suffix(".spz"),
    )


def _rewrite_if_spz_other_version(
    image_path: Path, ply_path: Path, spz_version: int
) -> Optional[PlySidecarResult]:
    """For a missing PLY whose ``.spz`` is current but in another version: rewrite
    it in ``spz_version`` without running SHARP. ``None`` when that does not apply
    or the rewrite failed (then the full pipeline runs)."""
    spz_path = ply_path.with_suffix(".spz")
    if not is_spz_current_for_image(ply_path, image_path, spz_version_of(spz_path) or 0):
        return None
    if not rewrite_spz_version(spz_path, spz_version):
        return None
    return PlySidecarResult(
        ok=True,
        image_path=image_path,
        ply_path=ply_path,
        message=f"SPZ rewritten as v{spz_version} (no new render)",
        spz_path=spz_path,
    )


def update_ply_sidecar(
    image_path: Path,
    *,
    skip_up_to_date: bool,
    limit_splats: bool = False,
    max_splats: Optional[int] = None,
    decimation_method: str = DEFAULT_DECIMATION_METHOD,
    sharp_size: int = DEFAULT_SHARP_SIZE,
    ply_output_path: Optional[Path] = None,
    export_spz: bool = True,
    spz_only: bool = False,
    remove_ply_after_spz: bool = True,
    spz_version: int = DEFAULT_SPZ_VERSION,
) -> PlySidecarResult:
    """Skip, top up missing SPZ, SPZ-only from existing PLY, or run the full pipeline.

    When ``skip_up_to_date`` is set and the PLY is already current, this
    avoids re-running inference: if ``export_spz`` is on but the ``.spz``
    sidecar is missing, only the SPZ conversion runs against the existing
    PLY; otherwise the file is reported as skipped.  When the PLY is missing
    but a current ``.spz`` sidecar exists (e.g. PLY was removed after a
    previous export), the file is also skipped — in both normal and
    ``spz_only`` modes.  In all other cases the full
    :func:`process_image_to_sidecar_ply` pipeline runs.

    When ``spz_only`` is set (with ``export_spz``) and a PLY already exists at
    the target path, SHARP is not run: optional ``limit_splats`` /
    ``max_splats`` runs :func:`decimate_ply` on that file, then
    ``export_ply_to_spz``.  If there is **no** PLY and no current ``.spz``,
    this falls back to the full pipeline.

    When ``remove_ply_after_spz`` is set, the target ``.ply`` is deleted after a
    successful ``.spz`` write (batch use; keeps disk usage down).

    ``.spz`` files are written in ``spz_version`` (one of ``SPZ_VERSIONS``); a
    sidecar in another version is not up to date and is written again.

    ``sharp_size`` is SHARP's input size (one of ``SHARP_SIZES``) when SHARP
    runs. A PLY or ``.spz`` made at another size still counts as up to date: the
    files do not record it, so force a re-render to change it.

    ``elapsed_seconds`` on the result is wall time for this call (including
    skip / SPZ-only paths).
    """
    t0 = time.perf_counter()
    inner = _update_ply_sidecar_inner(
        image_path,
        skip_up_to_date=skip_up_to_date,
        limit_splats=limit_splats,
        max_splats=max_splats,
        decimation_method=decimation_method,
        sharp_size=sharp_size,
        ply_output_path=ply_output_path,
        export_spz=export_spz,
        spz_only=spz_only,
        remove_ply_after_spz=remove_ply_after_spz,
        spz_version=spz_version,
    )
    return replace(inner, elapsed_seconds=time.perf_counter() - t0)


def _update_ply_sidecar_inner(
    image_path: Path,
    *,
    skip_up_to_date: bool,
    limit_splats: bool = False,
    max_splats: Optional[int] = None,
    decimation_method: str = DEFAULT_DECIMATION_METHOD,
    sharp_size: int = DEFAULT_SHARP_SIZE,
    ply_output_path: Optional[Path] = None,
    export_spz: bool = True,
    spz_only: bool = False,
    remove_ply_after_spz: bool = True,
    spz_version: int = DEFAULT_SPZ_VERSION,
) -> PlySidecarResult:
    image_path = image_path.resolve()
    ply_path = (
        sidecar_ply_path(image_path)
        if ply_output_path is None
        else ply_output_path.resolve()
    )

    if spz_only:
        if not export_spz:
            return PlySidecarResult(
                ok=False,
                image_path=image_path,
                ply_path=ply_path,
                message="SPZ-only mode requires Export SPZ to be enabled",
            )
        if not ply_path.is_file():
            if skip_up_to_date:
                skipped = _skip_if_spz_current(
                    image_path, ply_path, spz_version
                ) or _rewrite_if_spz_other_version(image_path, ply_path, spz_version)
                if skipped is not None:
                    return skipped
            return process_image_to_sidecar_ply(
                image_path,
                limit_splats=limit_splats,
                max_splats=max_splats,
                decimation_method=decimation_method,
                sharp_size=sharp_size,
                ply_output_path=ply_path,
                export_spz=export_spz,
                remove_ply_after_spz=remove_ply_after_spz,
                spz_version=spz_version,
            )
        if limit_splats and max_splats is not None and max_splats < 1:
            return PlySidecarResult(
                ok=False,
                image_path=image_path,
                ply_path=ply_path,
                message="max_splats must be at least 1",
            )

        spz_target = ply_path.with_suffix(".spz")
        if skip_up_to_date and spz_target.is_file():
            try:
                if (
                    spz_target.stat().st_mtime >= ply_path.stat().st_mtime
                    and spz_version_of(spz_target) == spz_version
                ):
                    return PlySidecarResult(
                        ok=True,
                        image_path=image_path,
                        ply_path=ply_path,
                        message="Skipped (SPZ up to date with PLY)",
                        skipped=True,
                    )
            except OSError:
                pass

        splat_count_full: Optional[int] = None
        try:
            splat_count_full = count_ply_vertices(ply_path)
        except (OSError, ValueError):
            pass

        splat_count = splat_count_full
        limit_applied = False
        decimate_error: Optional[str] = None

        decimate_note = ""
        if (
            limit_splats
            and max_splats is not None
            and splat_count_full is not None
            and splat_count_full > max_splats
        ):
            dres = decimate_ply(ply_path, max_splats, decimation_method)
            if dres.ok:
                splat_count = count_ply_vertices(ply_path)
                limit_applied = (
                    splat_count is not None and splat_count < splat_count_full
                )
                decimate_note = dres.note()
            else:
                decimate_error = (
                    "Decimation failed or splat-transform helper missing"
                )
                if dres.fallback_reason:
                    decimate_error += f" (Fast skipped: {dres.fallback_reason})"

        if export_ply_to_spz(ply_path, spz_target, spz_version):
            try:
                count = count_ply_vertices(ply_path)
            except (OSError, ValueError):
                count = splat_count
            msg = f"SPZ v{spz_version} exported (existing PLY only)"
            if count is not None:
                msg += f" - {count:,} splats"
            if limit_applied and splat_count_full is not None and count is not None:
                if splat_count_full > count:
                    msg += f" (from {splat_count_full:,}"
                    if decimate_note:
                        msg += f" via {decimate_note}"
                    msg += ")"
            elif decimate_note:
                msg += f" ({decimate_note})"
            if decimate_error:
                msg += f"; {decimate_error}"
            ply_removed = False
            if remove_ply_after_spz:
                ply_removed, note = try_remove_ply_after_spz(
                    ply_path, spz_target, remove_requested=True
                )
                if note:
                    msg += f"; {note}"
                elif ply_removed:
                    msg += "; PLY removed (only .spz kept)"
            return PlySidecarResult(
                ok=True,
                image_path=image_path,
                ply_path=ply_path,
                message=msg,
                splat_count=count,
                splat_count_full=splat_count_full if splat_count_full is not None else count,
                limit_applied=limit_applied,
                decimate_error=decimate_error,
                spz_path=spz_target,
                ply_removed=ply_removed,
            )
        err = "SPZ export failed (gaussforge missing or conversion error)"
        fail_msg = err
        if decimate_error:
            fail_msg = f"{err}; {decimate_error}"
        return PlySidecarResult(
            ok=False,
            image_path=image_path,
            ply_path=ply_path,
            message=fail_msg,
            splat_count=splat_count,
            splat_count_full=splat_count_full,
            limit_applied=limit_applied,
            decimate_error=decimate_error,
            spz_error=err,
        )

    if skip_up_to_date and not ply_path.is_file() and export_spz:
        skipped = _skip_if_spz_current(
            image_path, ply_path, spz_version
        ) or _rewrite_if_spz_other_version(image_path, ply_path, spz_version)
        if skipped is not None:
            return skipped

    if skip_up_to_date and ply_path.is_file():
        try:
            ply_stale = image_path.stat().st_mtime > ply_path.stat().st_mtime
        except OSError:
            ply_stale = True
        if not ply_stale:
            spz_target = ply_path.with_suffix(".spz")
            if export_spz and needs_spz_refresh(ply_path, spz_version):
                if export_ply_to_spz(ply_path, spz_target, spz_version):
                    try:
                        count = count_ply_vertices(ply_path)
                    except (OSError, ValueError):
                        count = None
                    msg = f"SPZ v{spz_version} exported (PLY current)"
                    if count is not None:
                        msg += f" — {count:,} splats"
                    ply_removed = False
                    if remove_ply_after_spz:
                        ply_removed, note = try_remove_ply_after_spz(
                            ply_path, spz_target, remove_requested=True
                        )
                        if note:
                            msg += f"; {note}"
                        elif ply_removed:
                            msg += "; PLY removed (only .spz kept)"
                    return PlySidecarResult(
                        ok=True,
                        image_path=image_path,
                        ply_path=ply_path,
                        message=msg,
                        splat_count=count,
                        splat_count_full=count,
                        spz_path=spz_target,
                        ply_removed=ply_removed,
                    )
                err = "SPZ export failed (gaussforge missing or conversion error)"
                return PlySidecarResult(
                    ok=False,
                    image_path=image_path,
                    ply_path=ply_path,
                    message=err,
                    spz_error=err,
                )
            return PlySidecarResult(
                ok=True,
                image_path=image_path,
                ply_path=ply_path,
                message="Skipped (PLY up to date)",
                skipped=True,
            )

    return process_image_to_sidecar_ply(
        image_path,
        limit_splats=limit_splats,
        max_splats=max_splats,
        decimation_method=decimation_method,
        sharp_size=sharp_size,
        ply_output_path=ply_path,
        export_spz=export_spz,
        remove_ply_after_spz=remove_ply_after_spz,
        spz_version=spz_version,
    )
