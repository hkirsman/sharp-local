# Using your own version of Bun or JavaScriptCore

The `splat-transform` helper is one program file with the Bun runtime inside.
Bun contains JavaScriptCore, part of WebKit, which is under the LGPL: you may
change it and use the helper with your version. This is how.

The helper has these parts, all with public source:

- **Bun 1.3.14**: <https://github.com/oven-sh/bun/tree/bun-v1.3.14>
- **JavaScriptCore**, commit `5488984d20e0dbfe4be2c3ba8fb18eb81a5e0e8b` of
  Bun's WebKit: <https://github.com/oven-sh/WebKit>
- **splat-transform 3.3.0**, the npm package `@playcanvas/splat-transform`:
  <https://github.com/playcanvas/splat-transform>
- **The build script**, `packaging/compile-splat-transform.sh` in Sharp Local:
  <https://github.com/hkirsman/sharp-local>

## Steps

1. Build Bun with your changes. "Building WebKit locally" in Bun's
   `CONTRIBUTING.md` explains how.
2. In `packaging/compile-splat-transform.sh`, add this to the `bun build`
   command for your system:

   ```bash
   --compile-executable-path=/path/to/your/bun
   ```

3. Run the script. It needs Bun 1.3.14 and npm, and writes new helpers to
   `vendor/splat-transform/`.
4. Sharp Local uses them the next time you run it from source. For a standalone
   app, build it again, or replace the `splat-transform-3.3.0-*` file inside it
   with yours, keeping the name. On a Mac, sign the app again after that:

   ```bash
   codesign --force --deep --sign - SharpWeb.app
   ```
