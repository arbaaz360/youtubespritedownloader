# Development guide

This guide is the durable handoff for continuing the project on another
computer or in a fresh Codex session.

## Product behavior

The GUI offers three modes:

1. **Video timeline thumbnails** downloads the highest-resolution storyboard
   YouTube exposes, splits it into individual JPEG previews, and can optionally
   retain original sprite sheets.
2. **Channel video links** exports de-duplicated public links from the channel's
   Videos, Shorts, and Streams tabs as TXT and CSV.
3. **Sprite sheets from exported list** downloads untouched storyboard sheets
   for every exported link, writes per-video and combined frame indexes, and
   processes several videos concurrently.

No mode downloads the full video or audio stream.

## Fresh-machine setup

### macOS

```bash
git clone https://github.com/arbaaz360/youtubespritedownloader.git
cd youtubespritedownloader
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[test,build]"
python -m pytest -q
python app.py
```

### Windows PowerShell

```powershell
git clone https://github.com/arbaaz360/youtubespritedownloader.git
cd youtubespritedownloader
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[test,build]"
python -m pytest -q
python app.py
```

If PowerShell blocks activation, use a process-scoped policy:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
```

## Architecture and data flow

```text
Tkinter app.py
  ├─ single video ──> storyboard_downloader.py
  ├─ channel URL ───> channel_exporter.py
  └─ exported list ─> batch_storyboard_downloader.py
                         ├─ ThreadPoolExecutor (one video per task)
                         ├─ one isolated YoutubeDL instance per task
                         ├─ original sheet HTTP downloads
                         ├─ per-video frame_index.csv
                         └─ combined all_frames.csv and batch reports
```

Worker threads communicate with the GUI through `self._events`. The Tkinter
main thread drains that queue every 100 ms. Never update a Tk widget directly
from a downloader thread.

## Storyboard selection and timestamps

`select_best_storyboard()` chooses the candidate with the largest individual
tile area, then uses frame rate as a tie-breaker. Larger tiles often have a
longer interval than lower-resolution storyboard levels.

yt-dlp exposes storyboard `fps` as `frame_count / duration`. That value is not
always the cadence used to generate the sheet. On long videos, dividing the
frame index by this derived fps causes visible timestamp drift. The helper
`storyboard_interval_seconds()` keeps sub-second levels as reported and snaps
larger levels to YouTube's discrete whole-second cadence. Timestamps are:

```text
timestamp_seconds = zero_based_frame_index * interval_seconds
```

The current traceability format is version 3. A row in `frame_index.csv` stores
both the YouTube timestamp URL and enough pixel coordinates to crop the native
tile without changing the original sheet.

## Batch concurrency

`download_sprite_sheets_from_list(..., max_workers=4)` accepts 1–8 workers.
Parallelism is deliberately video-level:

- independent videos can extract metadata and download sheets concurrently;
- sheets for one video remain sequential and ordered;
- each task constructs its own `YoutubeDL` instance;
- the coordinator writes reports and sorts results by original list index;
- progress measures completed/skipped videos, while activity text may describe
  any active worker.

Four workers is the default. Increasing to eight can be faster on a good
connection but also makes HTTP 429/403 throttling more likely. Failed entries
are recorded and can be retried with Resume enabled.

## Output contracts

Original batch sheets are named `sheet_0001.jpg`, `sheet_0002.jpg`, and so on.
They must remain byte-for-byte copies of the HTTP response.

Each video directory contains:

```text
sheet_*.jpg
frame_index.csv
video_metadata.json
```

The batch directory additionally contains:

```text
batch_manifest.csv
batch_metadata.json
all_frames.csv
failed_videos.txt
```

CSV files use UTF-8 with a BOM so Excel on Windows opens non-ASCII titles
correctly.

## Testing

Tests are offline and replace yt-dlp/network operations with fakes:

```bash
python -m pytest -q
```

Important regression coverage includes URL validation, filename portability,
sprite splitting, timestamp cadence, traceability migration, channel
de-duplication, resume behavior, per-video failure isolation, ordered manifests,
and proof that multiple videos execute concurrently.

When fixing a reported YouTube edge case, add the smallest metadata fixture
that reproduces it instead of making live network tests mandatory.

## Packaging

Build on the target platform:

```bash
python build_app.py
```

Outputs:

- macOS: `dist/YouTube Timeline & Channel Tools.app`
- Windows: `dist\YouTube Timeline & Channel Tools\YouTube Timeline & Channel Tools.exe`

The app is one-folder because the bundled Deno runtime and yt-dlp support files
must remain beside the executable. Zip the entire Windows folder for transfer.
Generated `build/`, `dist/`, and `.spec` files are intentionally ignored.

## Troubleshooting

- **YouTube asks for sign-in or returns 403/429:** update yt-dlp first, reduce
  parallel workers, wait, then rerun with Resume enabled.
- **ffmpeg warning:** storyboard-only operations do not normally require
  ffmpeg. It may still be useful for other yt-dlp formats.
- **No storyboard:** private, live, age-restricted, new, or certain unavailable
  videos may not expose one. The batch records the failure and continues.
- **macOS app will not open:** local PyInstaller builds are ad-hoc signed, not
  notarized. Build locally or apply the appropriate signing/notarization flow.
- **Windows binary missing:** it cannot be produced by the macOS build. Clone on
  Windows and run `python build_app.py` there.

## Suggested next work

- Add GitHub Actions jobs that run offline tests on macOS and Windows.
- Add release automation that builds platform-specific bundles on native
  runners and uploads whole-folder archives.
- Add an optional retry/backoff policy specialized for throttling responses.
- Add a GUI action for rebuilding traceability indexes without re-extracting
  every video.

When starting with Codex elsewhere, use a prompt such as:

> Read AGENTS.md and DEVELOPMENT.md completely, run the tests, summarize the
> current architecture, and then help me with [requested change]. Preserve all
> documented storyboard and traceability invariants.
