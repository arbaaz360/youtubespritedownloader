"""Download the actual video files from a channel, playlist or link list.

Separate from ``batch_storyboard_downloader``: that fetches storyboard sprite
sheets, this fetches the media itself, usually so the detector can be pointed at
it afterwards.

Resume is per video. A completed-video archive lives beside the output, so
re-running skips whatever finished; a video that failed part-way is simply
retried from the start next time. That is deliberate -- resuming a partial file
buys little when a failed download is usually a broken or unavailable video, and
it avoids reasoning about stale ``.part`` files.

Quality is chosen by *rank* rather than by pixel height, because what YouTube
offers varies per video: asking for 480p fails on a video that only has 360p and
720p, whereas "second highest" always resolves to something. Ranks clamp, so
"second highest" on a video with one stream downloads that one stream.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import yt_dlp

ProgressCallback = Callable[[int, int, str], None]
LogCallback = Callable[[str], None]

# Which player client yt-dlp uses decides BOTH what formats exist and whether
# they can actually be fetched. Measured 2026-08-18 on one channel video:
#
#   client         offers            downloads
#   web_embedded   8 rungs -> 2160p  OK        <- both, so this is the one
#   android_vr     8 rungs -> 2160p  403
#   tv_embedded    8 rungs -> 2160p  403
#   mweb           1 rung  ->  360p  OK
#   web / tv / ios --                error
#
# mweb is kept only as a fallback: it always works but caps at 360p, which is
# why an earlier "fix" that used it alone silently downgraded a 720p video to
# 360p (235 MB -> 84 MB). Probe and download must share the client, since
# format ids differ between them.
PLAYER_CLIENTS = ["web_embedded", "mweb"]
_EXTRACTOR_ARGS = {"youtube": {"player_client": PLAYER_CLIENTS}}

QUALITY_CHOICES = ("highest", "second_highest", "second_lowest", "lowest")
QUALITY_LABELS = {
    "highest": "Highest available",
    "second_highest": "2nd highest",
    "second_lowest": "2nd lowest",
    "lowest": "Lowest available",
}


class VideoDownloadError(RuntimeError):
    pass


class VideoDownloadCancelled(VideoDownloadError):
    pass


@dataclass
class VideoDownloadResult:
    output_directory: Path
    downloaded: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)
    total_bytes: int = 0

    @property
    def summary(self) -> str:
        gb = self.total_bytes / 2**30
        return (f"{len(self.downloaded)} downloaded ({gb:.2f} GB), "
                f"{len(self.skipped)} skipped, {len(self.failed)} failed")


# -- resume archive ------------------------------------------------------


def _archive_path(output_dir: Path) -> Path:
    return output_dir / ".downloaded.json"


def _load_archive(output_dir: Path) -> dict[str, str]:
    path = _archive_path(output_dir)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


# Workers share the archive file; a read-modify-write race would lose entries
# and re-download them on the next run.
_ARCHIVE_LOCK = threading.Lock()


def _record_done(output_dir: Path, video_id: str, filename: str) -> None:
    with _ARCHIVE_LOCK:
        archive = _load_archive(output_dir)
        archive[video_id] = filename
        _archive_path(output_dir).write_text(json.dumps(archive, indent=1), encoding="utf-8")


# -- enumeration ---------------------------------------------------------


def enumerate_videos(source: str, *, log: LogCallback) -> list[dict[str, Any]]:
    """Resolve a channel, playlist or single video URL to a list of entries.

    ``extract_flat`` keeps this fast: it lists the playlist without resolving
    each video's formats, which would otherwise mean one network round trip per
    video before anything downloads.
    """

    options = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "skip_download": True,
        "ignoreerrors": True,
        "extractor_args": _EXTRACTOR_ARGS,
    }
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(source, download=False)
    if not info:
        raise VideoDownloadError(f"Could not read anything from: {source}")

    entries: list[dict[str, Any]] = []
    seen: set[str] = set()

    def walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        children = node.get("entries")
        if children is not None:
            for child in children:
                walk(child)
            return
        video_id = node.get("id")
        if not video_id or video_id in seen:
            return
        seen.add(video_id)
        entries.append({
            "id": video_id,
            "title": node.get("title") or video_id,
            "url": node.get("url") or f"https://www.youtube.com/watch?v={video_id}",
        })

    walk(info)
    log(f"Found {len(entries)} video(s).")
    return entries


def load_link_list(path: str | Path) -> list[dict[str, Any]]:
    """Accept the TXT the channel exporter writes: one URL per line."""

    lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines()]
    urls = [ln for ln in lines if ln and not ln.startswith("#")]
    return [{"id": u.rsplit("=", 1)[-1], "title": u, "url": u} for u in urls]


# -- quality selection ---------------------------------------------------


def pick_format(formats: Iterable[dict[str, Any]], choice: str) -> tuple[str, str]:
    """Return (format_selector, human_description) for the requested rank.

    Ranks clamp to what exists, so "second highest" on a single-stream video
    resolves to that stream rather than failing -- which is the whole reason for
    ranking by position instead of by a pixel height that may not be offered.
    """

    heights = sorted({
        f["height"] for f in formats
        if f.get("height") and f.get("vcodec") not in (None, "none")
    })
    if not heights:
        return "bv*+ba/b", "best available (no height metadata)"

    index = {
        "highest": len(heights) - 1,
        "second_highest": len(heights) - 2,
        "second_lowest": 1,
        "lowest": 0,
    }[choice]
    index = max(0, min(index, len(heights) - 1))
    height = heights[index]
    # Prefer exactly this height; fall back to "at most" so a video whose audio
    # is only muxed at a nearby rung still yields a file.
    selector = f"bv*[height={height}]+ba/b[height={height}]/bv*[height<={height}]+ba/b"
    return selector, f"{height}p (of {len(heights)}: {', '.join(str(h) + 'p' for h in heights)})"


# -- download ------------------------------------------------------------


def download_videos(
    source: str,
    output_dir: str | Path,
    *,
    quality: str = "highest",
    max_videos: int | None = None,
    resume: bool = True,
    workers: int = 4,
    from_link_list: bool = False,
    cancel_event: threading.Event | None = None,
    progress_callback: ProgressCallback | None = None,
    log_callback: LogCallback | None = None,
) -> VideoDownloadResult:
    if quality not in QUALITY_CHOICES:
        raise VideoDownloadError(f"Unknown quality {quality!r}")

    output_dir = Path(output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    cancel_event = cancel_event or threading.Event()
    progress = progress_callback or (lambda _d, _t, _m: None)
    log = log_callback or (lambda _m: None)
    result = VideoDownloadResult(output_directory=output_dir)

    progress(0, 0, "Reading source…")
    entries = (load_link_list(source) if from_link_list
               else enumerate_videos(source, log=log))
    if max_videos:
        entries = entries[:max_videos]
        log(f"Limited to the first {len(entries)} video(s).")

    archive = _load_archive(output_dir) if resume else {}
    if archive:
        log(f"Resume: {len(archive)} video(s) already downloaded, skipping those.")

    total = len(entries)
    # Concurrency buys real throughput: 1 worker 8.4 MB/s, 8 -> 27, 12 -> 59,
    # 16 -> 58 (saturated). 12 is the knee; beyond it only load increases.
    # all from one IP with no failures. NOT because a connection is capped --
    # a single stream sustains ~16 MB/s and was measured at 85 MB/s on one file.
    # The gain comes from overlapping the ~2.9s metadata lookup each video needs
    # (20% of wall time on small files) and from CDN edge variance, which ran
    # 7-22 MB/s across three videos. No proxy or VPN needed.
    counter = {"done": 0}
    counter_lock = threading.Lock()

    def handle(index_entry):
        index, entry = index_entry
        if cancel_event.is_set():
            raise VideoDownloadCancelled("Cancelled.")
        video_id, title = entry["id"], entry["title"]

        def step(message: str) -> None:
            with counter_lock:
                progress(counter["done"], total, message)

        if video_id in archive:
            with counter_lock:
                counter["done"] += 1
                result.skipped.append(video_id)
            step(f"skipped (already have) {title[:50]}")
            return

        try:
            with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True,
                                   "skip_download": True,
                                   "extractor_args": _EXTRACTOR_ARGS}) as probe:
                info = probe.extract_info(entry["url"], download=False)
            selector, description = pick_format(info.get("formats") or [], quality)
            log(f"[{index}/{total}] {title[:60]} -> {description}")

            state = {"last": -1}

            def hook(status: dict[str, Any]) -> None:
                if cancel_event.is_set():
                    raise VideoDownloadCancelled("Cancelled.")
                if status.get("status") != "downloading":
                    return
                got = status.get("downloaded_bytes") or 0
                want = status.get("total_bytes") or status.get("total_bytes_estimate") or 0
                if not want:
                    return
                percent = int(got * 100 / want)
                if percent >= state["last"] + 10:
                    state["last"] = percent
                    step(f"[{index}/{total}] {percent:3d}% of {want / 2**20:6.0f} MB  {title[:36]}")

            options = {
                "quiet": True,
                "no_warnings": True,
                "noprogress": True,
                "format": selector,
                "outtmpl": str(output_dir / "%(title).80B [%(id)s].%(ext)s"),
                "merge_output_format": "mp4",
                "progress_hooks": [hook],
                "ignoreerrors": False,
                "retries": 3,
                "continuedl": True,
                "extractor_args": _EXTRACTOR_ARGS,
            }
            with yt_dlp.YoutubeDL(options) as ydl:
                ydl.download([entry["url"]])

            produced = sorted(output_dir.glob(f"*[[]{video_id}[]]*"))
            produced = [p for p in produced if p.suffix != ".part"]
            name = produced[0].name if produced else video_id
            size = produced[0].stat().st_size if produced else 0
            _record_done(output_dir, video_id, name)
            with counter_lock:
                counter["done"] += 1
                result.total_bytes += size
                result.downloaded.append(video_id)
            log(f"[{index}/{total}] saved {name[:60]} ({size / 2**20:.0f} MB)")
            step(f"[{index}/{total}] done {title[:44]}")
        except VideoDownloadCancelled:
            # Cancel abandons the partial too. Resume is per video, so a half
            # file is never continued -- leaving it just consumes disk until
            # someone notices (a cancelled run left 1.5 GB of .part behind).
            for partial in output_dir.glob(f"*[[]{video_id}[]]*.part"):
                try:
                    partial.unlink()
                except Exception:
                    pass
            raise
        except Exception as exc:
            # One bad video must not end the run. Its partial goes with it:
            # 11 failures once left 1.5 GB of .part behind, and over a
            # 405-video channel that fills a drive.
            for partial in output_dir.glob(f"*[[]{video_id}[]]*.part"):
                try:
                    partial.unlink()
                except Exception:
                    pass
            with counter_lock:
                counter["done"] += 1
                result.failed.append((video_id, str(exc)[:200]))
            log(f"[{index}/{total}] FAILED {title[:50]}: {str(exc)[:150]}")

    workers = max(1, min(workers, 16))
    log(f"Downloading with {workers} parallel connection(s).")
    if workers == 1:
        for pair in enumerate(entries, start=1):
            handle(pair)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(handle, enumerate(entries, start=1)))

    progress(total, total, result.summary)
    log(result.summary)
    return result
