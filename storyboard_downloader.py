"""Download and split YouTube timeline storyboards.

The public entry point is :func:`download_storyboard`.  The module deliberately
contains no GUI code so the network and image-processing behavior can be tested
independently from Tkinter.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from PIL import Image, UnidentifiedImageError
from yt_dlp import YoutubeDL
from yt_dlp.utils import DownloadError


ProgressCallback = Callable[[int, int, str], None]
LogCallback = Callable[[str], None]


class StoryboardError(RuntimeError):
    """Raised when storyboard discovery or processing cannot be completed."""


class DownloadCancelled(StoryboardError):
    """Raised after the caller asks an active download to stop."""


@dataclass(frozen=True)
class DownloadResult:
    output_directory: Path
    title: str
    video_id: str
    thumbnail_count: int
    width: int
    height: int
    interval_seconds: float
    storyboard_format_id: str


class _YtDlpLogger:
    def __init__(self, callback: LogCallback | None) -> None:
        self._callback = callback

    def _write(self, message: str) -> None:
        if self._callback and message:
            self._callback(_strip_ansi(message).strip())

    def debug(self, message: str) -> None:
        # yt-dlp sends ordinary informational lines through debug(), too.
        if not message.startswith("[debug]"):
            self._write(message)

    def info(self, message: str) -> None:
        self._write(message)

    def warning(self, message: str) -> None:
        self._write(f"Warning: {message}")

    def error(self, message: str) -> None:
        self._write(f"Error: {message}")


def normalize_youtube_url(value: str) -> str:
    """Return a validated YouTube URL, accepting a pasted Markdown link too."""

    value = value.strip()
    markdown_link = re.fullmatch(r"\[[^]]*]\((https?://[^)]+)\)", value)
    if markdown_link:
        value = markdown_link.group(1).strip()

    if not value:
        raise StoryboardError("Paste a YouTube video URL first.")

    parsed = urlparse(value)
    host = (parsed.hostname or "").lower().rstrip(".")
    allowed = (
        host == "youtu.be"
        or host == "youtube.com"
        or host.endswith(".youtube.com")
        or host == "youtube-nocookie.com"
        or host.endswith(".youtube-nocookie.com")
    )
    if parsed.scheme not in {"http", "https"} or not allowed:
        raise StoryboardError("Enter a complete youtube.com or youtu.be video URL.")
    return value


def sanitize_filename(value: str, fallback: str = "YouTube video") -> str:
    """Create a directory name that is valid on both macOS and Windows."""

    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    if not cleaned:
        cleaned = fallback

    windows_reserved = {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
    if cleaned.upper() in windows_reserved:
        cleaned = f"_{cleaned}"
    return cleaned[:120].rstrip(" .") or fallback


def select_best_storyboard(formats: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Select the storyboard with the largest individual thumbnail size."""

    candidates = [
        item
        for item in formats
        if isinstance(item, dict)
        and item.get("format_note") == "storyboard"
        and item.get("fragments")
        and _positive_int(item.get("width"))
        and _positive_int(item.get("height"))
    ]
    if not candidates:
        raise StoryboardError(
            "YouTube did not provide timeline preview thumbnails for this video. "
            "Live, private, age-restricted, or some newly uploaded videos may not have a storyboard."
        )

    return max(
        candidates,
        key=lambda item: (
            _positive_int(item.get("width")) * _positive_int(item.get("height")),
            _positive_float(item.get("fps")),
        ),
    )


def expected_frame_count(
    storyboard: dict[str, Any], video_duration: float | int | None
) -> int:
    rows = _positive_int(storyboard.get("rows"))
    columns = _positive_int(storyboard.get("columns"))
    fragments = storyboard.get("fragments") or []
    capacity = rows * columns * len(fragments)
    if capacity <= 0:
        return 0

    fps = _positive_float(storyboard.get("fps"))
    duration = _positive_float(video_duration)
    if fps and duration:
        return min(capacity, max(1, round(fps * duration)))

    fragment_duration = sum(
        _positive_float(fragment.get("duration"))
        for fragment in fragments
        if isinstance(fragment, dict)
    )
    if fps and fragment_duration:
        return min(capacity, max(1, round(fps * fragment_duration)))
    return capacity


def storyboard_interval_seconds(storyboard: dict[str, Any]) -> float:
    """Return the interval represented by consecutive storyboard tiles.

    yt-dlp derives storyboard ``fps`` from frame count and video duration.
    YouTube generates larger storyboard levels at discrete whole-second
    intervals, so using that derived value accumulates timestamp drift. Keep
    sub-second levels as-is and snap larger levels to their whole-second cadence.
    """

    fps = _positive_float(storyboard.get("fps"))
    if not fps:
        return 0.0
    interval = 1.0 / fps
    if interval < 0.75:
        return interval

    whole_seconds = round(interval)
    if whole_seconds > 0 and abs(interval - whole_seconds) <= max(
        0.15, whole_seconds * 0.15
    ):
        return float(whole_seconds)
    return interval


def split_sprite_sheet(
    sheet: Image.Image,
    *,
    tile_width: int,
    tile_height: int,
    rows: int,
    columns: int,
    limit: int | None = None,
) -> list[Image.Image]:
    """Split one storyboard sheet into row-major individual thumbnails."""

    if min(tile_width, tile_height, rows, columns) <= 0:
        raise StoryboardError("YouTube returned invalid storyboard dimensions.")
    if sheet.width < tile_width or sheet.height < tile_height:
        raise StoryboardError(
            f"A storyboard sheet was only {sheet.width}x{sheet.height}, smaller than "
            f"the expected {tile_width}x{tile_height} thumbnail."
        )

    result: list[Image.Image] = []
    maximum = rows * columns if limit is None else min(rows * columns, max(0, limit))
    for index in range(maximum):
        row, column = divmod(index, columns)
        left = column * tile_width
        top = row * tile_height
        right = min(left + tile_width, sheet.width)
        bottom = min(top + tile_height, sheet.height)
        if right - left != tile_width or bottom - top != tile_height:
            break
        result.append(sheet.crop((left, top, right, bottom)).convert("RGB"))
    return result


def download_storyboard(
    url: str,
    output_root: str | Path,
    *,
    keep_sprite_sheets: bool = False,
    cancel_event: threading.Event | None = None,
    progress_callback: ProgressCallback | None = None,
    log_callback: LogCallback | None = None,
) -> DownloadResult:
    """Download the best YouTube storyboard and save every tile as a JPEG."""

    normalized_url = normalize_youtube_url(url)
    output_root = Path(output_root).expanduser()
    cancel_event = cancel_event or threading.Event()
    progress = progress_callback or (lambda _done, _total, _message: None)
    log = log_callback or (lambda _message: None)

    _raise_if_cancelled(cancel_event)
    progress(0, 0, "Reading video information…")
    log("Reading video information from YouTube…")

    ydl_options: dict[str, Any] = {
        "quiet": True,
        "no_warnings": False,
        "noplaylist": True,
        "ignore_no_formats_error": True,
        "socket_timeout": 30,
        "retries": 3,
        "logger": _YtDlpLogger(log_callback),
    }
    deno_path = _find_deno_runtime()
    if deno_path:
        ydl_options["js_runtimes"] = {"deno": {"path": deno_path}}
        log("Using the bundled Deno runtime for YouTube extraction.")

    try:
        with YoutubeDL(ydl_options) as ydl:
            extracted = ydl.extract_info(normalized_url, download=False)
    except DownloadError as exc:
        raise StoryboardError(_friendly_download_error(str(exc))) from exc

    _raise_if_cancelled(cancel_event)
    info = _single_video_info(extracted)
    storyboard = select_best_storyboard(info.get("formats") or [])

    tile_width = _positive_int(storyboard.get("width"))
    tile_height = _positive_int(storyboard.get("height"))
    rows = _positive_int(storyboard.get("rows"))
    columns = _positive_int(storyboard.get("columns"))
    fps = _positive_float(storyboard.get("fps"))
    fragments = [
        fragment
        for fragment in (storyboard.get("fragments") or [])
        if isinstance(fragment, dict) and fragment.get("url")
    ]

    if min(tile_width, tile_height, rows, columns) <= 0 or not fragments:
        raise StoryboardError("YouTube returned incomplete storyboard metadata for this video.")

    frame_total = expected_frame_count(storyboard, info.get("duration"))
    if frame_total <= 0:
        raise StoryboardError("The storyboard did not contain any preview thumbnails.")

    title = str(info.get("title") or "YouTube video")
    video_id = str(info.get("id") or "unknown")
    output_root.mkdir(parents=True, exist_ok=True)
    output_directory = _unique_output_directory(output_root, title, video_id)
    frames_directory = output_directory / "thumbnails"
    frames_directory.mkdir(parents=True)
    sheets_directory = output_directory / "storyboard_sheets"
    if keep_sprite_sheets:
        sheets_directory.mkdir()

    interval_seconds = storyboard_interval_seconds(storyboard)
    format_id = str(storyboard.get("format_id") or "storyboard")
    log(
        f'Found "{title}" — {frame_total} previews at {tile_width}x{tile_height} '
        f"({format_id})."
    )
    progress(0, frame_total, f"Found {frame_total} timeline thumbnails")

    headers = {
        str(key): str(value)
        for key, value in (storyboard.get("http_headers") or {}).items()
        if key and value
    }
    saved = 0

    try:
        for sheet_index, fragment in enumerate(fragments, start=1):
            _raise_if_cancelled(cancel_event, output_directory)
            progress(
                saved,
                frame_total,
                f"Downloading storyboard sheet {sheet_index} of {len(fragments)}…",
            )
            image_bytes = _download_image(str(fragment["url"]), headers)

            try:
                sheet = Image.open(BytesIO(image_bytes))
                sheet.load()
            except (UnidentifiedImageError, OSError) as exc:
                raise StoryboardError(
                    f"YouTube returned an unreadable image for storyboard sheet {sheet_index}."
                ) from exc

            if keep_sprite_sheets:
                extension = _image_extension(sheet.format)
                (sheets_directory / f"sheet_{sheet_index:04d}.{extension}").write_bytes(
                    image_bytes
                )

            remaining = frame_total - saved
            tiles = split_sprite_sheet(
                sheet,
                tile_width=tile_width,
                tile_height=tile_height,
                rows=rows,
                columns=columns,
                limit=remaining,
            )
            if not tiles and remaining:
                raise StoryboardError(
                    f"Storyboard sheet {sheet_index} did not contain any complete thumbnails."
                )

            for tile in tiles:
                _raise_if_cancelled(cancel_event, output_directory)
                timestamp = saved * interval_seconds
                filename = f"{saved + 1:05d}_{format_timestamp(timestamp)}.jpg"
                tile.save(frames_directory / filename, "JPEG", quality=92, optimize=True)
                tile.close()
                saved += 1
                if saved == frame_total or saved % 5 == 0:
                    progress(
                        saved,
                        frame_total,
                        f"Saving thumbnail {saved} of {frame_total}…",
                    )
            sheet.close()
            if saved >= frame_total:
                break
    except DownloadCancelled:
        raise
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise StoryboardError(
            f"The storyboard download failed: {exc}. Partial files are in {output_directory}"
        ) from exc

    if saved != frame_total:
        log(f"YouTube advertised {frame_total} previews; {saved} complete images were available.")

    metadata = {
        "source_url": normalized_url,
        "video_id": video_id,
        "title": title,
        "upload_date": str(info.get("upload_date") or ""),
        "storyboard_format_id": format_id,
        "thumbnail_width": tile_width,
        "thumbnail_height": tile_height,
        "thumbnail_count": saved,
        "interval_seconds": interval_seconds,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "thumbnail_directory": "thumbnails",
        "kept_storyboard_sheets": keep_sprite_sheets,
    }
    (output_directory / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    progress(saved, saved, f"Done — saved {saved} thumbnails")
    log(f"Finished. Saved {saved} thumbnails to {output_directory}")
    return DownloadResult(
        output_directory=output_directory,
        title=title,
        video_id=video_id,
        thumbnail_count=saved,
        width=tile_width,
        height=tile_height,
        interval_seconds=interval_seconds,
        storyboard_format_id=format_id,
    )


def format_timestamp(seconds: float) -> str:
    total_milliseconds = max(0, round(seconds * 1000))
    total_seconds, milliseconds = divmod(total_milliseconds, 1000)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}-{minutes:02d}-{seconds:02d}.{milliseconds:03d}"


def _download_image(url: str, headers: dict[str, str]) -> bytes:
    request = Request(url, headers=headers)
    with urlopen(request, timeout=30) as response:
        declared_size = response.headers.get("Content-Length")
        if declared_size and int(declared_size) > 50 * 1024 * 1024:
            raise StoryboardError("A storyboard sheet was unexpectedly larger than 50 MB.")
        data = response.read(50 * 1024 * 1024 + 1)
    if len(data) > 50 * 1024 * 1024:
        raise StoryboardError("A storyboard sheet was unexpectedly larger than 50 MB.")
    return data


def _single_video_info(extracted: Any) -> dict[str, Any]:
    if not extracted:
        raise StoryboardError("YouTube did not return information for that URL.")
    if isinstance(extracted, dict) and extracted.get("_type") in {"playlist", "multi_video"}:
        for entry in extracted.get("entries") or []:
            if isinstance(entry, dict):
                return entry
        raise StoryboardError("The URL did not contain a downloadable video.")
    if not isinstance(extracted, dict):
        raise StoryboardError("YouTube returned an unsupported response for that URL.")
    return extracted


def _find_deno_runtime() -> str | None:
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


def _unique_output_directory(root: Path, title: str, video_id: str) -> Path:
    stem = sanitize_filename(f"{title} [{video_id}]")
    candidate = root / stem
    counter = 2
    while candidate.exists():
        candidate = root / f"{stem} ({counter})"
        counter += 1
    return candidate


def _raise_if_cancelled(
    cancel_event: threading.Event, partial_directory: Path | None = None
) -> None:
    if cancel_event.is_set():
        message = "Download cancelled."
        if partial_directory:
            message += f" Partial files were kept in {partial_directory}"
        raise DownloadCancelled(message)


def _positive_int(value: Any) -> int:
    try:
        result = int(value)
        return result if result > 0 else 0
    except (TypeError, ValueError, OverflowError):
        return 0


def _positive_float(value: Any) -> float:
    try:
        result = float(value)
        return result if result > 0 else 0.0
    except (TypeError, ValueError, OverflowError):
        return 0.0


def _friendly_download_error(message: str) -> str:
    cleaned = _strip_ansi(message).strip()
    cleaned = re.sub(r"^(?:ERROR:\s*)+", "", cleaned)
    if "Sign in to confirm" in cleaned or "not a bot" in cleaned.lower():
        return (
            "YouTube asked for sign-in verification. Try again later or from a different network. "
            f"Details: {cleaned}"
        )
    return f"Could not read that YouTube video: {cleaned}"


def _strip_ansi(value: str) -> str:
    return re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", value)


def _image_extension(image_format: str | None) -> str:
    return {
        "JPEG": "jpg",
        "PNG": "png",
        "WEBP": "webp",
    }.get((image_format or "").upper(), "jpg")
