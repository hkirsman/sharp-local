# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added

- **Version** next to **Export SPZ**, in SharpBatch, SharpWeb and the command
  line (`--spz-version 2|3`): 3 is the default and works as before, 2 is for
  viewers that read only version 2, such as the Meta Spatial SDK on Quest. A
  batch run treats a `.spz` in the other version as out of date; when its PLY
  was removed, the `.spz` is rewritten from itself, with no new render (#57).

### Changed

- Each splat takes about 1.4 s less after the model has run (about 12% on an
  M4): the PLY is written in a fraction of the time and the splat shapes are
  worked out faster. The files are the same as before (#61).

## [0.3.0] - 2026-12-03

Limiting the splat count can take about a second instead of ten, memory goes
back down after each splat, and other devices on the network can use the HTTP
server.

### Added

- **Method** menu next to **Max splats**, in SharpBatch, SharpWeb and the
  command line: **Uniform** (the default, works the same as before),
  **Adaptive** (keeps more detail in some places, about 7.5 s slower per photo
  at 700,000 splats) and **Fast (GPU, experimental)** (about 1 s instead of
  about 10 s). Fast uses Uniform instead when a file is not a SHARP splat
  (#38, #46).
- **Allow other devices on this network** next to **Start server**, off by
  default. When it is on, the server shows the address to type on a phone or
  headset (#35).
- HTTP API: `/transform` and `/api/generate` take `decimate` (`uniform`,
  `adaptive` or `fast`). `/transform` takes `spz_version` (`2` or `3`, default
  `3`) for viewers that read only SPZ version 2, such as the Meta Spatial SDK
  on Quest 3 (#38, #52).
- `bootstrap.bat`, the Windows setup script, next to `bootstrap.sh` (#50).

### Changed

- The app frees its GPU working memory after each splat and keeps the model
  loaded. On a 32 GB Apple silicon Mac, memory after a splat is now 7-8 GB
  instead of 14-15 GB, and splats take the same time. Before, the first splat
  after a long idle could take 30-60 s while macOS read that memory back in
  (#54).

### Fixed

- **Stop server** now really stops the server, so **Start server** works
  again without restarting the app (#32).
- On macOS, **Limit splat count** could be skipped, with "splat-transform
  missing or failed" in the log (#34).

## Earlier releases

[0.2.0](https://github.com/hkirsman/sharp-local/releases/tag/v0.2.0) and
[0.1.0](https://github.com/hkirsman/sharp-local/releases/tag/v0.1.0): notes on
GitHub.

[0.3.0]: https://github.com/hkirsman/sharp-local/compare/v0.2.0...v0.3.0
