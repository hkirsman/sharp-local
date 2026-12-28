# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

## [0.4.1] - 2026-12-28

### Added

- SharpWeb and SharpBatch say so when **Fast** is chosen on a computer without
  a GPU it can use, where Uniform runs instead.

### Fixed

- The 0.4.0 Windows apps could not load SHARP: SharpWeb stayed at "Loading..."
  and showed "Cannot reach API". The build left out compiled files that
  torchvision 0.29 had renamed. The 0.4.0 macOS apps have them (#75).
- The Fast method never worked on Windows: it could not replace the PLY file,
  so splat-transform reduced it instead.
- **Limit splat count** with Uniform, the default, never finished on Windows.

## [0.4.0] - 2026-12-27

### Added

- An MIT license for Sharp Local's own code. The SHARP model and the code
  adapted from Apple's ml-sharp keep Apple's terms; see **License** in the
  README. The license texts for ml-sharp and the `splat-transform` helpers now
  come with the standalone apps.
- **SHARP size** in SharpBatch, SharpWeb, the command line (`--sharp-size`)
  and the HTTP API (`sharp_size`): 1536 (the default, as before) or 2688.
  2688 gives 3.61 million splats instead of 1.18 million and finer detail, but
  SHARP takes about 5x as long. It is larger than the size SHARP was trained
  at. To reduce a 2688 splat, use the Fast method: splat-transform crashed on
  3.6 million splats.
- **Version** next to **Export SPZ**, in SharpBatch, SharpWeb and the command
  line (`--spz-version 2|3`): 3 is the default and works as before, 2 is for
  viewers that read only version 2, such as the Meta Spatial SDK. A
  batch run treats a `.spz` in the other version as out of date; when its PLY
  was removed, the `.spz` is rewritten from itself, with no new render (#57).
- **Reset view** in the SharpWeb 3D view, or the **R** key, goes back to where
  the photo was taken from (#66).

### Changed

- SharpWeb has a new look. The 3D view takes most of the window, **Generate**
  sits right under the photo, and the settings are grouped below it. A spinner
  shows in the 3D view while a splat is made. A photo the browser cannot show,
  such as HEIC in most browsers, is listed by its file name.
- New logo, a box on a dark tile, for SharpBatch, SharpWeb and the browser tab.
- Scrolling and the arrow keys move through a scene at a steady speed. Before,
  each step was shorter than the last, until scrolling stopped.
- The left and right arrow keys move sideways. They used to move back and
  forward, and tilted the picture.
- The **Method** menu says what each method is for, the default first:
  **Uniform - recommended**, **Adaptive - slower, fewer holes** and **Fast -
  quickest, for browsing**. Fast is no longer marked experimental. The help no
  longer says Uniform uses less memory: reducing to 700,000 splats, Adaptive
  peaked lower (#63).
- The batch window lists each option under the checkbox it belongs to, and
  greys out the whole line when that checkbox is off. **SPZ from existing PLY
  only** is now **Reuse existing PLY files, only convert them to SPZ**. The
  batch's state shows next to **Batch progress**, and nothing while idle (#64).
- **Skip up-to-date PLY** is gone from the batch window: **Reprocess all** alone
  decides, like `--force-all` on the command line. Off, photos whose PLY or
  `.spz` is up to date are skipped, also when **Watch folder** sees a file
  change (#64).
- **Stop** is greyed out unless photos are waiting, and the next step stands
  out: **Download** while the model is missing, then **Start batch** (#64).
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
  another computer (#35).
- HTTP API: `/transform` and `/api/generate` take `decimate` (`uniform`,
  `adaptive` or `fast`). `/transform` takes `spz_version` (`2` or `3`, default
  `3`) for viewers that read only SPZ version 2, such as the Meta Spatial SDK
  (#38, #52).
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

[0.4.1]: https://github.com/hkirsman/sharp-local/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/hkirsman/sharp-local/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/hkirsman/sharp-local/compare/v0.2.0...v0.3.0
