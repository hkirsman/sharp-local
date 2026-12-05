# Core ML SHARP experiment (#59)

Standalone A/B for Sharp Local: **PyTorch MPS** vs community
[Core ML SHARP](https://huggingface.co/pearsonkyle/Sharp-coreml) on the same
photo. Both paths write a splat PLY (what Sharp Local ships). Not wired into
the product.

Related: [PyStereo#22](https://github.com/hkirsman/PyStereo/issues/22) (stereo
bar is higher there).

## Prerequisites

- This repo's `.venv` with `ml-sharp` ready (`./bootstrap.sh`)
- SHARP checkpoint already downloaded (`python -m sharp_local_batch --download-model`)
- Core ML package + compiled Swift runner on disk (do not commit the ~2.5 GB model):

```bash
# one-time (from anywhere)
huggingface-cli download --include sharp.mlpackage/ \
  --local-dir /path/to/sharp-coreml pearsonkyle/Sharp-coreml
swiftc -O -o /path/to/run_sharp /path/to/sharp-coreml/sharp.swift \
  -framework CoreML -framework CoreImage -framework AppKit
```

A local copy of `sharp.swift` sits in this folder for reference; prefer the
runner you already compiled next to the mlpackage.

## Run

From the sharp-local repo root (or this worktree), with the venv active:

```bash
export SHARP_COREML_MODEL=/path/to/sharp.mlpackage
export SHARP_COREML_RUNNER=/path/to/run_sharp

.venv/bin/python experiments/coreml_ab/bench_ply.py \
  /path/to/photo.jpg \
  --out experiments/coreml_ab/out
```

Defaults (if env vars unset) look for the Vaela scratch paths used in the
first A/B:

- model: `../tmp/sharp-coreml-ab/sharp.mlpackage` (from a Vaela monorepo layout)
- runner: `../tmp/sharp-coreml-ab/bench/run_sharp`

Open `experiments/coreml_ab/out/index.html` for timings. Drop the PLYs into
Sharp Local's web UI / viewer to compare visually.

## What it measures

- PyTorch: `get_predictor` + `predict_image` + `save_ply` (cold + warm)
- Core ML: Swift `run_sharp` with `-f` matched so
  `disparity_factor = f_px / original_width` (same rule as PyStereo fair compare)
- Vertex counts from each PLY header

No product code changes in this experiment.
