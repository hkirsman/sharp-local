# Vendored splat-transform helpers

Pinned standalone CLIs for optional splat count reduction (`--limit-splats` /
"Limit splat count"). Built with Bun from `@playcanvas/splat-transform` using a
stub `webgpu` so Dawn native addons are not required. Sharp Local always runs
the helper with `-g cpu`.

- `VERSION` - npm package version pin
- `splat-transform-<ver>-darwin-arm64`
- `splat-transform-<ver>-windows-x64.exe`
- `licenses/` - license texts of the code inside the helpers: splat-transform
  (PlayCanvas), spz (Niantic), fzstd, libwebp (Google) and the Bun runtime. The
  standalone apps include them. `bun-rebuild.md` there tells how to build the
  helpers with your own version of Bun.

Rebuild (infrequent):

```bash
./packaging/compile-splat-transform.sh
```

The script refreshes the license texts of splat-transform, spz and Bun. fzstd
and libwebp are built into the npm package without theirs: when bumping the
version, check that it still uses the same libraries. Update the versions in
`licenses/bun-rebuild.md` too when splat-transform or Bun changes.

Committed as normal git binaries (keep each file under GitHub's 100 MB limit).
See [docs/DECISIONS.md](../../docs/DECISIONS.md) Decision 1 (no Git LFS).
