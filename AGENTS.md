# Codex project instructions

Read this file and `DEVELOPMENT.md` before changing the project. This is a
cross-platform Tkinter application for downloading YouTube timeline storyboards
and exporting public channel links.

## Start here

Run these commands before and after a meaningful change:

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

Use Python 3.10 or newer with Tkinter. The project currently targets macOS and
Windows. Build distributables on the target operating system with:

```bash
python -m pip install -e ".[build]"
python build_app.py
```

PyInstaller does not cross-compile the Windows app from macOS or vice versa.
The Windows result is an entire one-folder bundle; do not distribute only its
`.exe`.

## Non-negotiable invariants

- `sheet_*.jpg` files are YouTube's original response bytes. Never resize,
  recompress, annotate, watermark, or otherwise rewrite them.
- Traceability belongs in `frame_index.csv`, `all_frames.csv`, and JSON
  metadata—not on the images.
- A frame maps to its sheet by row-major tile coordinates. Preserve the stored
  sheet number, tile number, row, column, x/y coordinates, width, and height.
- Do not calculate long-video timestamps as `frame_index / yt-dlp fps`.
  yt-dlp derives that rate from duration and frame count, which accumulates
  drift. Use `storyboard_interval_seconds()` and multiply the zero-based frame
  index by the resulting discrete YouTube interval.
- If traceability semantics or its schema change, bump `traceability_version`
  and provide a safe migration path. Current version: 3.
- Batch parallelism is across videos. Each worker owns its own `YoutubeDL`
  instance. Do not share one `YoutubeDL` object between threads.
- Keep worker counts bounded (currently 1–8, default 4) to reduce YouTube
  throttling. Results and manifests must remain in original link-list order
  even when videos finish out of order.
- Preserve resume and cancellation behavior. Existing non-empty sheets are
  reused, complete videos are skipped, and partial output remains recoverable.
- Never commit downloaded media, user exports, reports, virtual environments,
  PyInstaller output, caches, or credentials.

## Module ownership

- `app.py`: Tkinter UI, background task orchestration, and event-queue updates.
  Tk widgets must only be mutated on the main/UI thread.
- `storyboard_downloader.py`: one-video storyboard discovery, splitting, file
  naming, and shared storyboard interval logic.
- `channel_exporter.py`: channel Videos/Shorts/Streams enumeration and TXT/CSV
  exports.
- `batch_storyboard_downloader.py`: resumable original-sheet batches,
  video-level parallelism, manifests, and frame traceability indexes.
- `build_app.py`: native one-folder PyInstaller build with the Deno runtime.
- `scripts/rebuild_traceability.py`: migration utility for an existing batch;
  it must not alter original sheet images.
- `tests/`: offline unit tests. Network access must not be required.

## Change checklist

1. Keep networking and image logic outside the Tkinter UI where practical.
2. Add or update offline tests for behavior changes, including failure and
   resume paths.
3. Run the complete test suite.
4. For GUI changes, verify controls disable while running and recover after
   success, cancellation, and error.
5. For packaging changes, build on the affected operating system and retain
   the full generated folder/app bundle.
6. Update `README.md` and `DEVELOPMENT.md` when user-visible behavior or an
   architectural invariant changes.

## Current known state

- The source supports macOS and Windows.
- A macOS arm64 `.app` has been tested locally, but build artifacts are ignored
  and are not stored in Git.
- A Windows `.exe` must be built on Windows; no Windows binary is checked in.
- YouTube and yt-dlp change over time. Prefer updating yt-dlp and adding a
  regression test before introducing extractor-specific workarounds.
