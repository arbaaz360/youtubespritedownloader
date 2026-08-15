# YouTube Timeline & Channel Tools

A small desktop application for macOS and Windows. It can download YouTube's
timeline-preview storyboard as individual timestamped JPEGs, or enumerate all
public video links from a YouTube channel.

## Features

- Paste any public `youtube.com` or `youtu.be` video URL.
- Automatically chooses the highest-resolution storyboard.
- Saves every preview as an individual JPEG named with its timeline timestamp.
- Optional preservation of YouTube's original sprite sheets.
- Responsive GUI with progress, cancellation, and an **Open Output Folder** button.
- Uses a bundled Deno runtime for current YouTube extraction requirements.
- Exports de-duplicated channel links from Videos, Shorts, and Streams.
- Writes both a simple TXT list and a metadata-rich CSV spreadsheet.
- Downloads the highest-quality original storyboard sheets for every video in
  an exported TXT or CSV list.
- Resumes interrupted channel batches and skips videos already completed.
- Processes 1–8 videos concurrently during sprite-sheet batches (four by
  default).

## Run from source

Install Python 3.10 or newer **with Tkinter support**. The installers from
[python.org](https://www.python.org/downloads/) include Tkinter on both macOS
and Windows. Then open Terminal (macOS) or PowerShell (Windows) in this folder
and run:

### macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
python app.py
```

### Windows

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install .
python app.py
```

Choose a task in the GUI, then paste either a video URL or channel URL:

```text
https://www.youtube.com/watch?v=WQm6ZJ921y8
https://www.youtube.com/@OpenAI
```

Each run creates a new folder containing:

```text
Video title [video-id]/
├── thumbnails/
│   ├── 00001_00-00-00.000.jpg
│   ├── 00002_00-00-05.000.jpg
│   └── ...
├── storyboard_sheets/       # only when the checkbox is enabled
└── metadata.json
```

The preview interval and image size are chosen by YouTube and vary by video.

Channel exports create a separate directory containing:

```text
Channel name [channel-id]/
├── video_links.txt
├── video_links.csv
└── metadata.json
```

The CSV includes the video ID, title, canonical URL, content type, duration,
upload date, live status, availability, and view count when YouTube exposes
those fields. Videos duplicated across tabs are written only once.

## Download sprite sheets for an exported channel

1. Run **Channel video links** to create `video_links.txt` and
   `video_links.csv`.
2. Choose **Sprite sheets from exported list**.
3. Select either exported list, choose **Parallel video downloads**, and click
   **Download Sprite Sheets**. Four workers is the recommended default; reduce
   it if YouTube begins throttling requests.

The batch creates:

```text
Channel name [channel-id] - sprite sheets/
├── 00001 - First video [video-id]/
│   ├── sheet_0001.jpg
│   ├── sheet_0002.jpg
│   ├── frame_index.csv
│   └── video_metadata.json
├── 00002 - Second video [video-id]/
│   └── ...
├── batch_manifest.csv
├── batch_metadata.json
├── all_frames.csv
└── failed_videos.txt
```

Each video gets the highest-resolution storyboard YouTube exposes. Files named
`sheet_*.jpg` are the untouched originals; the app never prints timestamps or
other text onto them. Each video's `frame_index.csv` maps every tile to its video
URL, original sheet, row, column, pixel coordinates, `HH:MM:SS.mmm` timestamp,
precise decimal timestamp, and a clickable timestamped YouTube URL.
`all_frames.csv` combines those mappings for the entire channel in one file.

The timestamp is calculated from the zero-based frame position and YouTube's
discrete storyboard interval. Multiple videos are processed concurrently, while
the sheets within each video remain ordered. The batch continues when an
individual video is unavailable or has no storyboard. Keep **Resume previous
batch** enabled when restarting: completed videos are skipped, and partially
downloaded videos continue using their existing sheets.

Large channels can take a long time and may produce many files. The operation
downloads storyboard images only—not video or audio streams.

## Build a native app

PyInstaller must build on the target operating system: build the `.app` on
macOS and the `.exe` on Windows.

```bash
python -m pip install ".[build]"
python build_app.py
```

The result is written to `dist/`:

- macOS: `dist/YouTube Timeline & Channel Tools.app`
- Windows: `dist/YouTube Timeline & Channel Tools/YouTube Timeline & Channel Tools.exe`

The build is intentionally **one-folder** rather than one-file. This lets the
included Deno runtime start reliably on both platforms. You can zip the whole
generated folder on Windows; do not distribute only the `.exe` inside it.

## Tests

```bash
python -m pip install ".[test]"
python -m pytest
```

## Continue development with Codex

After cloning the repository on another machine, ask Codex to read
[`AGENTS.md`](AGENTS.md) and [`DEVELOPMENT.md`](DEVELOPMENT.md) before making
changes. Those files document the architecture, safety invariants, timestamp
logic, parallel-download design, verification commands, and platform-specific
packaging workflow.

## Notes

- Some live, private, age-restricted, or very new videos do not expose a
  storyboard.
- YouTube may occasionally require sign-in verification based on the network.
- Channel exports include only content visible to the current unauthenticated
  session. Private, deleted, and unlisted videos cannot be discovered.
- Only download material you are permitted to use, and respect YouTube's terms
  and the video owner's rights.
