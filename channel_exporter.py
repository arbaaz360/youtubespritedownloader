"""Enumerate the public videos exposed by a YouTube channel."""

from __future__ import annotations

import csv
import json
import re
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import urlparse, urlunparse

from yt_dlp import YoutubeDL
from yt_dlp.utils import DownloadError

from storyboard_downloader import sanitize_filename


ProgressCallback = Callable[[int, int, str], None]
LogCallback = Callable[[str], None]


class ChannelExportError(RuntimeError):
    """Raised when a channel cannot be enumerated or exported."""


class ChannelExportCancelled(ChannelExportError):
    """Raised after the caller asks an active channel export to stop."""


@dataclass(frozen=True)
class ChannelVideo:
    video_id: str
    title: str
    url: str
    content_type: str
    duration_seconds: int | None
    upload_date: str
    live_status: str
    availability: str
    view_count: int | None


@dataclass(frozen=True)
class ChannelExportResult:
    output_directory: Path
    channel_name: str
    channel_id: str
    link_count: int
    text_file: Path
    csv_file: Path
    counts_by_type: dict[str, int]


class _YtDlpLogger:
    def __init__(self, callback: LogCallback | None) -> None:
        self._callback = callback

    def _write(self, message: str) -> None:
        if self._callback and message:
            cleaned = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", message).strip()
            if cleaned:
                self._callback(cleaned)

    def debug(self, message: str) -> None:
        if message.startswith("[debug]") or message.startswith(
            "[download] Downloading item"
        ):
            return
        self._write(message)

    def info(self, message: str) -> None:
        self._write(message)

    def warning(self, message: str) -> None:
        self._write(f"Warning: {message}")

    def error(self, message: str) -> None:
        self._write(f"Error: {message}")


def normalize_channel_url(value: str) -> str:
    """Return a canonical YouTube channel root URL."""

    value = value.strip()
    markdown_link = re.fullmatch(r"\[[^]]*]\((https?://[^)]+)\)", value)
    if markdown_link:
        value = markdown_link.group(1).strip()
    if not value:
        raise ChannelExportError("Paste a YouTube channel URL first.")

    parsed = urlparse(value)
    host = (parsed.hostname or "").lower().rstrip(".")
    if parsed.scheme not in {"http", "https"} or not (
        host == "youtube.com" or host.endswith(".youtube.com")
    ):
        raise ChannelExportError("Enter a complete youtube.com channel URL.")

    parts = [part for part in parsed.path.split("/") if part]
    if not parts:
        raise ChannelExportError("The URL does not identify a YouTube channel.")

    first = parts[0]
    if first.startswith("@") and len(first) > 1:
        channel_parts = [first]
    elif first in {"channel", "c", "user"} and len(parts) >= 2:
        channel_parts = parts[:2]
    elif len(parts) == 1 and first not in {
        "watch",
        "playlist",
        "shorts",
        "live",
        "results",
        "feed",
    }:
        # Legacy custom channel URLs such as youtube.com/SomeChannelName.
        channel_parts = [first]
    else:
        raise ChannelExportError(
            "Use a channel URL such as https://www.youtube.com/@ChannelName"
        )

    return urlunparse(("https", "www.youtube.com", f"/{'/'.join(channel_parts)}", "", "", ""))


def channel_tab_urls(
    channel_url: str, *, include_shorts_and_streams: bool = True
) -> list[tuple[str, str]]:
    base = normalize_channel_url(channel_url).rstrip("/")
    tabs = [("video", f"{base}/videos")]
    if include_shorts_and_streams:
        tabs.extend(
            [
                ("short", f"{base}/shorts"),
                ("stream", f"{base}/streams"),
            ]
        )
    return tabs


def export_channel_links(
    url: str,
    output_root: str | Path,
    *,
    include_shorts_and_streams: bool = True,
    cancel_event: threading.Event | None = None,
    progress_callback: ProgressCallback | None = None,
    log_callback: LogCallback | None = None,
) -> ChannelExportResult:
    """Enumerate channel tabs and write de-duplicated TXT and CSV files."""

    channel_url = normalize_channel_url(url)
    output_root = Path(output_root).expanduser()
    cancel_event = cancel_event or threading.Event()
    progress = progress_callback or (lambda _done, _total, _message: None)
    log = log_callback or (lambda _message: None)
    tabs = channel_tab_urls(
        channel_url, include_shorts_and_streams=include_shorts_and_streams
    )

    _raise_if_cancelled(cancel_event)
    progress(0, len(tabs), "Reading channel information…")
    log(f"Enumerating channel: {channel_url}")

    ydl_options: dict[str, Any] = {
        "quiet": True,
        "no_warnings": False,
        "extract_flat": True,
        "skip_download": True,
        "ignoreerrors": True,
        "lazy_playlist": False,
        "socket_timeout": 30,
        "retries": 3,
        "logger": _YtDlpLogger(log_callback),
    }
    deno_path = _find_deno_runtime()
    if deno_path:
        ydl_options["js_runtimes"] = {"deno": {"path": deno_path}}

    videos: dict[str, ChannelVideo] = {}
    channel_name = "YouTube channel"
    channel_id = "unknown"
    tab_errors: list[str] = []

    with YoutubeDL(ydl_options) as ydl:
        for tab_index, (content_type, tab_url) in enumerate(tabs, start=1):
            _raise_if_cancelled(cancel_event)
            label = {"video": "Videos", "short": "Shorts", "stream": "Streams"}[
                content_type
            ]
            progress(tab_index - 1, len(tabs), f"Reading channel {label}…")
            log(f"Reading {label}: {tab_url}")
            try:
                info = ydl.extract_info(tab_url, download=False)
            except DownloadError as exc:
                tab_errors.append(f"{label}: {_clean_download_error(str(exc))}")
                log(f"Could not read the {label} tab; continuing.")
                continue

            if isinstance(info, dict):
                discovered_name = _channel_name_from_info(info)
                if discovered_name:
                    channel_name = discovered_name
                discovered_id = info.get("channel_id") or info.get("uploader_id")
                if discovered_id:
                    channel_id = str(discovered_id)

            added = 0
            for entry in _iter_video_entries(info):
                _raise_if_cancelled(cancel_event)
                video = _video_from_entry(entry, content_type)
                if not video or video.video_id in videos:
                    continue
                videos[video.video_id] = video
                added += 1
            log(f"Found {added} new links in {label} ({len(videos)} unique total).")
            progress(tab_index, len(tabs), f"Collected {len(videos)} unique links")

    if not videos:
        details = f" Details: {'; '.join(tab_errors)}" if tab_errors else ""
        raise ChannelExportError(
            "No public video links were found. Check that the channel URL is correct and public."
            + details
        )

    _raise_if_cancelled(cancel_event)
    output_root.mkdir(parents=True, exist_ok=True)
    output_directory = _unique_output_directory(output_root, channel_name, channel_id)
    output_directory.mkdir(parents=True)

    text_file = output_directory / "video_links.txt"
    csv_file = output_directory / "video_links.csv"
    ordered_videos = list(videos.values())
    text_file.write_text(
        "\n".join(video.url for video in ordered_videos) + "\n", encoding="utf-8"
    )
    with csv_file.open("w", newline="", encoding="utf-8-sig") as handle:
        fieldnames = list(asdict(ordered_videos[0]).keys())
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(asdict(video) for video in ordered_videos)

    counts_by_type = {
        content_type: sum(video.content_type == content_type for video in ordered_videos)
        for content_type in ("video", "short", "stream")
    }
    metadata = {
        "source_channel_url": channel_url,
        "channel_name": channel_name,
        "channel_id": channel_id,
        "unique_link_count": len(ordered_videos),
        "counts_by_type": counts_by_type,
        "included_shorts_and_streams": include_shorts_and_streams,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "files": [text_file.name, csv_file.name],
    }
    (output_directory / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    progress(len(tabs), len(tabs), f"Done — exported {len(ordered_videos)} unique links")
    log(f"Finished. Exported {len(ordered_videos)} unique links to {output_directory}")
    return ChannelExportResult(
        output_directory=output_directory,
        channel_name=channel_name,
        channel_id=channel_id,
        link_count=len(ordered_videos),
        text_file=text_file,
        csv_file=csv_file,
        counts_by_type=counts_by_type,
    )


def _iter_video_entries(value: Any) -> Iterable[dict[str, Any]]:
    if not isinstance(value, dict):
        return
    entries = value.get("entries")
    if entries is not None:
        for entry in entries:
            if isinstance(entry, dict) and entry.get("entries") is not None:
                yield from _iter_video_entries(entry)
            elif isinstance(entry, dict):
                yield entry
        return
    if value.get("id"):
        yield value


def _video_from_entry(entry: dict[str, Any], content_type: str) -> ChannelVideo | None:
    video_id = str(entry.get("id") or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{6,20}", video_id):
        return None
    duration = entry.get("duration")
    try:
        duration_seconds = int(duration) if duration is not None else None
    except (TypeError, ValueError, OverflowError):
        duration_seconds = None
    view_count = entry.get("view_count")
    try:
        parsed_view_count = int(view_count) if view_count is not None else None
    except (TypeError, ValueError, OverflowError):
        parsed_view_count = None

    return ChannelVideo(
        video_id=video_id,
        title=str(entry.get("title") or ""),
        url=f"https://www.youtube.com/watch?v={video_id}",
        content_type=content_type,
        duration_seconds=duration_seconds,
        upload_date=str(entry.get("upload_date") or ""),
        live_status=str(entry.get("live_status") or ""),
        availability=str(entry.get("availability") or ""),
        view_count=parsed_view_count,
    )


def _channel_name_from_info(info: dict[str, Any]) -> str:
    name = info.get("channel") or info.get("uploader") or info.get("playlist_uploader")
    if name:
        return str(name)
    title = str(info.get("title") or "")
    return re.sub(r"\s*[-–—]\s*(Videos|Shorts|Streams)$", "", title, flags=re.I).strip()


def _unique_output_directory(root: Path, channel_name: str, channel_id: str) -> Path:
    identifier = f" [{channel_id}]" if channel_id and channel_id != "unknown" else ""
    stem = sanitize_filename(f"{channel_name}{identifier}", "YouTube channel")
    candidate = root / stem
    counter = 2
    while candidate.exists():
        candidate = root / f"{stem} ({counter})"
        counter += 1
    return candidate


def _find_deno_runtime() -> str | None:
    # Keep this local so the channel exporter also works if used independently.
    import shutil
    import sys

    if getattr(sys, "frozen", False):
        bundle_root = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
        executable_name = "deno.exe" if sys.platform == "win32" else "deno"
        bundled = bundle_root / "deno_runtime" / executable_name
        if bundled.is_file():
            return str(bundled)
    try:
        import deno

        executable = deno.find_deno_bin()
        if executable and Path(executable).is_file():
            return str(executable)
    except (ImportError, AttributeError, OSError):
        pass
    return shutil.which("deno")


def _raise_if_cancelled(cancel_event: threading.Event) -> None:
    if cancel_event.is_set():
        raise ChannelExportCancelled("Channel export cancelled.")


def _clean_download_error(message: str) -> str:
    cleaned = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", message).strip()
    return re.sub(r"^(?:ERROR:\s*)+", "", cleaned)
