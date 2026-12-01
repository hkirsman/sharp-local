# GPU decimation experiment (#46)

Standalone scripts, not used by Sharp Local.

- `gpu_decimate.py in.ply out.ply 700000` - merges 2x2 blocks of SHARP's
  splat grid on the GPU (PyTorch MPS, else CPU) until the target count.
  Exits without writing when the file is not laid out as SHARP's grid.
  `COLOR_W` (default 1000) and `OPACITY` (`mean`, `area`, `max`) tune it.
- `compare.py full.ply name=decimated.ply ...` - renders each file from the
  photo's camera and 10 cm to each side and prints PSNR against the full
  splat. Needs a PyStereo checkout: `PYSTEREO_ROOT=/path/to/pystereo`.
  `EYES=0` renders the straight view only. About 36 s per view on an M4.

Run both with `.venv/bin/python`. Results so far are in #46.
