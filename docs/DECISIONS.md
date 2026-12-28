# Sharp Local: Architecture Decision Log

This log tracks the major technical and packaging decisions made during the
development of Sharp Local.

---

### Decision 1: Skip Git LFS for vendored splat-transform helpers
*   **Date:** August 2026
*   **Context:** Packaged SharpBatch / SharpWeb apps need a standalone
    `splat-transform` CLI for optional splat count reduction. Bun
    `--compile` produces platform binaries of ~67 MB (macOS arm64) and
    ~100 MB (Windows x64). GitHub warns above 50 MB and hard-rejects above
    100 MB. Git LFS was considered for storage.
*   **Decision:** Commit the helpers as normal git blobs under
    `vendor/splat-transform/` (no `.gitattributes` LFS tracking). Keep each
    file under GitHub's 100 MB hard limit. Rebuild infrequently via
    `packaging/compile-splat-transform.sh`.
*   **Why:** Both current binaries fit under 100 MB (Windows is close at
    ~99.94 MB). Skipping LFS keeps clone/setup simple - no `git lfs install`
    requirement for contributors. Soft 50 MB warnings on push are acceptable.
    Revisit LFS (or release-asset hosting) if a future Bun / package bump
    pushes any helper over 100 MB.

### Decision 2: Explicit SHARP checkpoint download (never on inference)
*   **Date:** August 2026
*   **Context:** The first Generate / batch job used
    ``torch.hub.load_state_dict_from_url``, which blocked the UI for minutes
    with only a stdout progress bar. Users had no way to free ~2.6 GB later.
*   **Decision:** Download the Apple SHARP `.pt` only when asked, in the
    background, with status (`idle` / `downloading` / `ready` /
    `error`), web banner + batch **SHARP model** group + CLI
    `--download-model` / `--remove-model`. ``get_predictor()`` loads from the
    local torch-hub cache only; `/api/generate` and `/transform` return 503
    until ready. Delete unloads RAM first and only unlinks the allowlisted
    checkpoint path.
*   **Why:** Users choose when to spend download and disk; generation must not
    hang on an opaque Hub fetch. Progress belongs in the UI, not buried in logs.

### Decision 3: Stay on splat-transform 3.3.0
*   **Date:** November 2026
*   **Status:** Active. Revisit when a release fixes a problem Sharp Local hits.
*   **Context:** Sharp Local runs one command of the vendored helper:
    `-g cpu --max-workers 0 <in.ply> --decimate|--decimate-adaptive <n> <out.ply>`. Upstream
    reached 3.12.0 in November 2026 (`npm view @playcanvas/splat-transform
    version`); most releases since 3.3.0 change SOG, LOD and HTML output, which
    Sharp Local does not write.
*   **Decision:** Keep `vendor/splat-transform/VERSION` at 3.3.0. Adaptive
    decimation (#38) runs on it, with `--scratch-dir` set to a temporary
    directory so spill files never land beside the user's photos.
*   **Why:** From 3.11.0 (playcanvas/splat-transform#370) a decimated PLY
    stores `opacity_linear` instead of the standard `opacity`, since merged
    splats may exceed opacity 1. The SPZ export, the browser viewer and
    clients of `/transform` expect `opacity` and have not been tried with
    `opacity_linear`. `--ply-logit-opacity` writes `opacity` again, but as
    infinite logits for fully opaque or transparent splats, untried as well. What a bump would buy is
    small or already handled: a 25-30% faster adaptive planner and no spill
    files (playcanvas/splat-transform#324). It would also mean rebuilding
    with the Bun `webgpu` stub against a WebGPU package that changed several
    times since, with the Windows helper already near GitHub's 100 MB limit
    (Decision 1).
