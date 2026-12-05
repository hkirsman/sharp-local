#!/usr/bin/env python3
"""A/B: Sharp Local PyTorch SHARP vs Core ML Swift PLY predict (#59).

Writes two PLYs + a small HTML timing report. Does not change product code.

Example:
  SHARP_COREML_MODEL=... SHARP_COREML_RUNNER=... \\
    .venv/bin/python experiments/coreml_ab/bench_ply.py photo.jpg --out experiments/coreml_ab/out
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _default_model() -> Path:
    env = os.environ.get("SHARP_COREML_MODEL")
    if env:
        return Path(env).expanduser().resolve()
    # Vaela monorepo sibling scratch (optional)
    cand = ROOT.parent / "tmp" / "sharp-coreml-ab" / "sharp.mlpackage"
    return cand.resolve()


def _default_runner() -> Path:
    env = os.environ.get("SHARP_COREML_RUNNER")
    if env:
        return Path(env).expanduser().resolve()
    cand = ROOT.parent / "tmp" / "sharp-coreml-ab" / "bench" / "run_sharp"
    return cand.resolve()


def _count_ply_vertices(ply_path: Path) -> int | None:
    try:
        with ply_path.open("r", encoding="ascii", errors="replace") as f:
            for line in f:
                if line.startswith("element vertex"):
                    return int(line.split()[-1])
                if line.strip() == "end_header":
                    break
    except OSError:
        return None
    return None


def _pytorch_predict(image_path: Path, ply_path: Path, *, unload_first: bool) -> dict:
    from sharp_local_batch.core import get_predictor, gpu_turn, unload_predictor

    ensure = __import__("sharp_local_batch.core", fromlist=["ensure_sharp_imports"])
    ensure.ensure_sharp_imports()
    from sharp.cli.predict import predict_image
    from sharp.utils import io as sharp_io
    from sharp.utils.gaussians import save_ply
    import torch

    if unload_first:
        unload_predictor()

    ply_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with gpu_turn():
        predictor, device_str = get_predictor()
        image, _, f_px = sharp_io.load_rgb(image_path)
        height, width = int(image.shape[0]), int(image.shape[1])
        device = torch.device(device_str)
        gaussians = predict_image(predictor, image, f_px, device)
        save_ply(gaussians, f_px, (height, width), ply_path)
    wall = time.perf_counter() - t0
    return {
        "wall_s": round(wall, 2),
        "device": device_str,
        "f_px": float(f_px),
        "width": width,
        "height": height,
        "n_gaussians": _count_ply_vertices(ply_path),
        "ply": str(ply_path),
    }


def _coreml_focal_for_match(f_px: float, width: int) -> float:
    """Swift uses disparity = f_cli / 1536; match PyTorch f_px / width."""
    return float(f_px) * 1536.0 / float(width)


def _coreml_predict(
    image_path: Path,
    ply_path: Path,
    *,
    runner: Path,
    model: Path,
    f_cli: float,
) -> dict:
    ply_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(runner),
        "-m",
        str(model),
        "-i",
        str(image_path),
        "-o",
        str(ply_path),
        "-f",
        str(f_cli),
        "-d",
        "1.0",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    out = (proc.stdout or "") + (proc.stderr or "")
    infer_s = None
    for line in out.splitlines():
        # e.g. "Generated 1179648 Gaussians in 8.02s"
        if "Gaussians in " in line and "s" in line:
            try:
                infer_s = float(line.rsplit(" in ", 1)[1].rstrip("s").strip())
            except ValueError:
                pass
    if proc.returncode != 0:
        raise RuntimeError(
            f"Core ML runner failed ({proc.returncode}):\n{out[-2000:]}"
        )
    return {
        "wall_s": round(wall, 2),
        "infer_s": infer_s,
        "f_cli": f_cli,
        "n_gaussians": _count_ply_vertices(ply_path),
        "ply": str(ply_path),
        "log_tail": "\n".join(out.splitlines()[-12:]),
    }


def _write_html(out_dir: Path, report: dict) -> Path:
    html_path = out_dir / "index.html"
    pt = report["pytorch"]
    cm = report["coreml"]
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sharp Local Core ML A/B</title>
<style>
  body {{ font: 15px/1.45 -apple-system, BlinkMacSystemFont, sans-serif;
         margin: 24px; color: #111; max-width: 820px; }}
  table {{ border-collapse: collapse; width: 100%; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #ddd; }}
  code {{ font-size: 0.9em; }}
  .muted {{ color: #666; }}
</style>
</head>
<body>
<h1>Sharp Local: PyTorch vs Core ML PLY</h1>
<p class="muted">
  Issue <a href="https://github.com/hkirsman/sharp-local/issues/59">#59</a>.
  Photo: <code>{report["photo"]}</code>
  ({pt["width"]}&times;{pt["height"]}).
  Ran {report["when"]}.
</p>
<table>
  <thead>
    <tr><th>Path</th><th>Cold</th><th>Warm</th><th>Gaussians</th></tr>
  </thead>
  <tbody>
    <tr>
      <td>PyTorch ({pt["device"]})</td>
      <td>{pt["cold_wall_s"]} s wall</td>
      <td>{pt["warm_wall_s"]} s wall</td>
      <td>{pt["n_gaussians"]}</td>
    </tr>
    <tr>
      <td>Core ML Swift</td>
      <td>{cm["cold_infer_s"]} s infer / {cm["cold_wall_s"]} s wall</td>
      <td>{cm["warm_infer_s"]} s infer / {cm["warm_wall_s"]} s wall</td>
      <td>{cm["n_gaussians"]}</td>
    </tr>
  </tbody>
</table>
<p>
  Matched disparity: PyTorch <code>f_px/width = {pt["f_px"]:.4f}/{pt["width"]}</code>;
  Core ML <code>-f {cm["f_cli"]:.4f}</code> (= f_px &times; 1536 / width).
</p>
<ul>
  <li>PyTorch PLY: <code>{Path(pt["ply_warm"]).name}</code></li>
  <li>Core ML PLY: <code>{Path(cm["ply_warm"]).name}</code></li>
</ul>
<p class="muted">
  Open both in Sharp Local's viewer to compare visually. Model and runner are
  not in this repo - see README.md.
</p>
</body>
</html>
"""
    html_path.write_text(html, encoding="utf-8")
    return html_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path, help="Input image")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/coreml_ab/out"),
        help="Output directory for PLYs + report",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Core ML .mlpackage (or SHARP_COREML_MODEL)",
    )
    parser.add_argument(
        "--runner",
        type=Path,
        default=None,
        help="Compiled run_sharp binary (or SHARP_COREML_RUNNER)",
    )
    args = parser.parse_args()

    photo = args.photo.expanduser().resolve()
    out_dir = args.out.expanduser().resolve()
    model = (args.model or _default_model()).expanduser().resolve()
    runner = (args.runner or _default_runner()).expanduser().resolve()

    if not photo.is_file():
        print(f"Photo not found: {photo}", file=sys.stderr)
        return 1
    weight = model / "Data" / "com.apple.CoreML" / "weights" / "weight.bin"
    if not model.is_dir() or not weight.is_file():
        print(
            f"Core ML package missing or incomplete: {model}\n"
            f"Expected weight.bin at {weight}\n"
            "Set SHARP_COREML_MODEL or pass --model. Do not re-download unless asked.",
            file=sys.stderr,
        )
        return 1
    if not runner.is_file():
        print(
            f"Core ML runner not found: {runner}\n"
            "Set SHARP_COREML_RUNNER or pass --runner.",
            file=sys.stderr,
        )
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)

    print("=== 1) PyTorch cold ===", flush=True)
    pt_cold = _pytorch_predict(photo, out_dir / "pytorch_cold.ply", unload_first=True)
    print(pt_cold, flush=True)

    print("=== 2) PyTorch warm ===", flush=True)
    pt_warm = _pytorch_predict(photo, out_dir / "pytorch_warm.ply", unload_first=False)
    print(pt_warm, flush=True)

    f_cli = _coreml_focal_for_match(pt_warm["f_px"], pt_warm["width"])
    print(f"=== 3) Core ML cold ( -f {f_cli} ) ===", flush=True)
    cm_cold = _coreml_predict(
        photo, out_dir / "coreml_cold.ply", runner=runner, model=model, f_cli=f_cli
    )
    print({k: v for k, v in cm_cold.items() if k != "log_tail"}, flush=True)

    print("=== 4) Core ML warm ===", flush=True)
    cm_warm = _coreml_predict(
        photo, out_dir / "coreml_warm.ply", runner=runner, model=model, f_cli=f_cli
    )
    print({k: v for k, v in cm_warm.items() if k != "log_tail"}, flush=True)

    report = {
        "when": datetime.now().strftime("%Y-%m-%d %H:%M:%S %Z").strip(),
        "photo": str(photo),
        "model": str(model),
        "runner": str(runner),
        "pytorch": {
            "device": pt_warm["device"],
            "f_px": pt_warm["f_px"],
            "width": pt_warm["width"],
            "height": pt_warm["height"],
            "n_gaussians": pt_warm["n_gaussians"],
            "cold_wall_s": pt_cold["wall_s"],
            "warm_wall_s": pt_warm["wall_s"],
            "ply_cold": pt_cold["ply"],
            "ply_warm": pt_warm["ply"],
        },
        "coreml": {
            "f_cli": f_cli,
            "n_gaussians": cm_warm["n_gaussians"],
            "cold_wall_s": cm_cold["wall_s"],
            "cold_infer_s": cm_cold["infer_s"],
            "warm_wall_s": cm_warm["wall_s"],
            "warm_infer_s": cm_warm["infer_s"],
            "ply_cold": cm_cold["ply"],
            "ply_warm": cm_warm["ply"],
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    html = _write_html(out_dir, report)
    print(f"Wrote {out_dir / 'report.json'}", flush=True)
    print(f"Wrote {html}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
