"""Resumable batch downloads of original YouTube storyboard sprite sheets."""

from __future__ import annotations

import csv
import json
import re
import shutil
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from io import BytesIO
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse
from urllib.request import Request, urlopen

from PIL import Image, UnidentifiedImageError
from yt_dlp import YoutubeDL
from yt_dlp.utils import DownloadError

from storyboard_downloader import (
    StoryboardError,
    expected_frame_count,
    normalize_youtube_url,
    sanitize_filename,
    select_best_storyboard,
    storyboard_interval_seconds,
)


ProgressCallback = Callable[[int, int, str], None]
LogCallback = Callable[[str], None]

FRAME_INDEX_FIELDS = [
    "video_id",
    "title",
    "source_url",
    "video_directory",
    "frame_number",
    "frame_index",
    "timestamp",
    "timestamp_seconds",
    "youtube_timestamp_url",
    "original_sheet",
    "sheet_number",
    "tile_number",
    "row",
    "column",
    "x",
    "y",
    "width",
    "height",
]


class BatchStoryboardError(RuntimeError):
    """Raised when a batch cannot be prepared or processed."""


class BatchStoryboardCancelled(BatchStoryboardError):
    """Raised after the caller asks an active batch to stop."""


@dataclass(frozen=True)
class BatchItemResult:
    index: int
    url: str
    video_id: str
    title: str
    status: str
    sheet_count: int
    frame_count: int
    tile_width: int
    tile_height: int
    interval_seconds: float
    output_directory: str
    frame_index_file: str
    error: str


@dataclass(frozen=True)
class BatchStoryboardResult:
    output_directory: Path
    total_links: int
    downloaded_count: int
    skipped_count: int
    failed_count: int
    total_sheet_count: int
    manifest_file: Path
    failures_file: Path
    combined_frame_index_file: Path


class _YtDlpLogger:
    def __init__(self, callback: LogCallback | None) -> None:
        self._callback = callback

    def _write(self, message: str) -> None:
        if not self._callback or not message:
            return
        cleaned = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", message).strip()
        if cleaned:
            self._callback(cleaned)

    def debug(self, message: str) -> None:
        if message.startswith("[debug]"):
            return
        self._write(message)

    def info(self, message: str) -> None:
        self._write(message)

    def warning(self, message: str) -> None:
        self._write(f"Warning: {message}")

    def error(self, message: str) -> None:
        self._write(f"Error: {message}")


def load_video_links(list_file: str | Path) -> list[str]:
    """Load and de-duplicate video URLs from an exported TXT or CSV file."""

    path = Path(list_file).expanduser()
    if not path.is_file():
        raise BatchStoryboardError(f"Link-list file not found: {path}")

    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "url" not in reader.fieldnames:
                raise BatchStoryboardError('The CSV file must contain a column named "url".')
            raw_values = [str(row.get("url") or "") for row in reader]
    else:
        raw_values = path.read_text(encoding="utf-8-sig").splitlines()

    links: list[str] = []
    seen: set[str] = set()
    for line_number, raw_value in enumerate(raw_values, start=1):
        value = raw_value.strip()
        if not value or value.startswith("#"):
            continue
        try:
            normalized = normalize_youtube_url(value)
        except StoryboardError as exc:
            raise BatchStoryboardError(
                f"Invalid YouTube URL on row {line_number}: {value} ({exc})"
            ) from exc
        identity = _video_id_from_url(normalized) or normalized
        if identity in seen:
            continue
        seen.add(identity)
        links.append(normalized)

    if not links:
        raise BatchStoryboardError("The selected file does not contain any YouTube video links.")
    return links


def download_sprite_sheets_from_list(
    list_file: str | Path,
    output_root: str | Path,
    *,
    resume: bool = True,
    max_workers: int = 4,
    cancel_event: threading.Event | None = None,
    progress_callback: ProgressCallback | None = None,
    log_callback: LogCallback | None = None,
) -> BatchStoryboardResult:
    """Download original storyboard sheets, processing videos in parallel."""

    if isinstance(max_workers, bool) or not isinstance(max_workers, int):
        raise BatchStoryboardError("Parallel workers must be a whole number from 1 to 8.")
    if not 1 <= max_workers <= 8:
        raise BatchStoryboardError("Parallel workers must be between 1 and 8.")

    list_path = Path(list_file).expanduser().resolve()
    links = load_video_links(list_path)
    output_root = Path(output_root).expanduser()
    output_root.mkdir(parents=True, exist_ok=True)
    cancel_event = cancel_event or threading.Event()
    progress = progress_callback or (lambda _done, _total, _message: None)
    log = log_callback or (lambda _message: None)

    batch_label = list_path.parent.name if list_path.stem == "video_links" else list_path.stem
    batch_stem = sanitize_filename(f"{batch_label} - sprite sheets", "Channel sprite sheets")
    batch_directory = output_root / batch_stem
    if not resume:
        batch_directory = _unique_directory(batch_directory)
    batch_directory.mkdir(parents=True, exist_ok=True)

    completed = _load_completed_videos(batch_directory) if resume else {}
    results_by_index: dict[int, BatchItemResult] = {}
    total = len(links)
    progress(0, total, f"Loaded {total} unique video links")
    log(f"Loaded {total} unique links from {list_path}")
    if resume and completed:
        log(f"Resume enabled: found {len(completed)} previously completed videos.")
    log(f"Using {max_workers} parallel video worker{'s' if max_workers != 1 else ''}.")

    ydl_options: dict[str, Any] = {
        "quiet": True,
        "no_warnings": False,
        "noplaylist": True,
        "ignore_no_formats_error": True,
        "socket_timeout": 30,
        "retries": 3,
        "sleep_interval_requests": 0.25,
        "logger": _YtDlpLogger(log_callback),
    }
    deno_path = _find_deno_runtime()
    if deno_path:
        ydl_options["js_runtimes"] = {"deno": {"path": deno_path}}

    queued: list[tuple[int, str, str | None]] = []
    for index, url in enumerate(links, start=1):
        hinted_id = _video_id_from_url(url)
        if hinted_id and hinted_id in completed:
            item = _skipped_result(index, url, completed[hinted_id])
            results_by_index[index] = item
            log(f"[{index}/{total}] Skipped completed video: {item.title or hinted_id}")
        else:
            queued.append((index, url, hinted_id))

    completed_count = len(results_by_index)
    progress_lock = threading.Lock()

    def current_results() -> list[BatchItemResult]:
        return [results_by_index[key] for key in sorted(results_by_index)]

    def worker_progress(_done: int, _total: int, message: str) -> None:
        with progress_lock:
            done = completed_count
        progress(done, total, message)

    def process_video(index: int, url: str) -> BatchItemResult:
        _raise_if_cancelled(cancel_event, batch_directory)
        log(f"[{index}/{total}] Reading {url}")
        worker_progress(0, total, f"Video {index} of {total}: reading metadata…")
        with YoutubeDL(dict(ydl_options)) as ydl:
            return _download_video_storyboard(
                ydl,
                index=index,
                total=total,
                url=url,
                batch_directory=batch_directory,
                cancel_event=cancel_event,
                progress=worker_progress,
            )

    try:
        if completed_count:
            progress(
                completed_count,
                total,
                f"Skipped {completed_count} previously completed videos",
            )
            _write_batch_reports(
                batch_directory, list_path, current_results(), total, "running"
            )

        with ThreadPoolExecutor(
            max_workers=min(max_workers, max(1, len(queued))),
            thread_name_prefix="storyboard-video",
        ) as executor:
            futures: dict[Future[BatchItemResult], tuple[int, str, str | None]] = {
                executor.submit(process_video, index, url): (index, url, hinted_id)
                for index, url, hinted_id in queued
            }
            for future in as_completed(futures):
                index, url, hinted_id = futures[future]
                try:
                    item = future.result()
                    log(
                        f"[{index}/{total}] Saved {item.sheet_count} sheets for "
                        f"{item.title} [{item.video_id}]"
                    )
                except BatchStoryboardCancelled:
                    cancel_event.set()
                    for pending in futures:
                        pending.cancel()
                    raise
                except Exception as exc:
                    cleaned_error = _clean_error(exc)
                    item = BatchItemResult(
                        index=index,
                        url=url,
                        video_id=hinted_id or "",
                        title="",
                        status="failed",
                        sheet_count=0,
                        frame_count=0,
                        tile_width=0,
                        tile_height=0,
                        interval_seconds=0.0,
                        output_directory="",
                        frame_index_file="",
                        error=cleaned_error,
                    )
                    log(f"[{index}/{total}] Failed: {cleaned_error}")

                results_by_index[index] = item
                with progress_lock:
                    completed_count += 1
                    done = completed_count
                progress(done, total, f"Processed {done} of {total} videos")
                _write_batch_reports(
                    batch_directory, list_path, current_results(), total, "running"
                )
    except BatchStoryboardCancelled:
        results = current_results()
        _write_batch_reports(batch_directory, list_path, results, total, "cancelled")
        _write_combined_frame_index(batch_directory)
        raise

    results = current_results()
    _write_batch_reports(batch_directory, list_path, results, total, "complete")
    _write_combined_frame_index(batch_directory)
    result = _batch_result(batch_directory, total, results)
    progress(total, total, f"Done — downloaded sprite sheets for {result.downloaded_count} videos")
    log(
        f"Finished: {result.downloaded_count} downloaded, {result.skipped_count} skipped, "
        f"{result.failed_count} failed."
    )
    return result


def _download_video_storyboard(
    ydl: YoutubeDL,
    *,
    index: int,
    total: int,
    url: str,
    batch_directory: Path,
    cancel_event: threading.Event,
    progress: ProgressCallback,
) -> BatchItemResult:
    try:
        extracted = ydl.extract_info(url, download=False)
    except DownloadError as exc:
        raise BatchStoryboardError(_clean_error(exc)) from exc
    _raise_if_cancelled(cancel_event, batch_directory)
    info = _single_video_info(extracted)
    storyboard = select_best_storyboard(info.get("formats") or [])

    video_id = str(info.get("id") or _video_id_from_url(url) or "unknown")
    title = str(info.get("title") or "YouTube video")
    fragments = [
        fragment
        for fragment in (storyboard.get("fragments") or [])
        if isinstance(fragment, dict) and fragment.get("url")
    ]
    if not fragments:
        raise BatchStoryboardError("YouTube returned a storyboard without downloadable sheets.")

    video_directory = _find_or_create_video_directory(
        batch_directory, index, title, video_id
    )
    headers = {
        str(key): str(value)
        for key, value in (storyboard.get("http_headers") or {}).items()
        if key and value
    }

    saved = 0
    sheet_paths: list[Path] = []
    for sheet_index, fragment in enumerate(fragments, start=1):
        _raise_if_cancelled(cancel_event, batch_directory)
        existing = list(video_directory.glob(f"sheet_{sheet_index:04d}.*"))
        existing = [path for path in existing if path.suffix != ".part" and path.stat().st_size]
        if existing:
            sheet_paths.append(sorted(existing)[0])
            saved += 1
            continue
        progress(
            index - 1,
            total,
            f"Video {index} of {total}: sheet {sheet_index} of {len(fragments)}…",
        )
        image_bytes = _download_bytes(str(fragment["url"]), headers)
        try:
            with Image.open(BytesIO(image_bytes)) as image:
                image.verify()
                extension = _image_extension(image.format)
        except (UnidentifiedImageError, OSError) as exc:
            raise BatchStoryboardError(
                f"Storyboard sheet {sheet_index} was not a readable image."
            ) from exc

        destination = video_directory / f"sheet_{sheet_index:04d}.{extension}"
        temporary = video_directory / f"sheet_{sheet_index:04d}.{extension}.part"
        temporary.write_bytes(image_bytes)
        temporary.replace(destination)
        sheet_paths.append(destination)
        saved += 1

    interval_seconds = storyboard_interval_seconds(storyboard)
    tile_width = _positive_int(storyboard.get("width"))
    tile_height = _positive_int(storyboard.get("height"))
    rows = _positive_int(storyboard.get("rows"))
    columns = _positive_int(storyboard.get("columns"))
    frame_count = expected_frame_count(storyboard, info.get("duration"))
    indexed_frame_count = _write_traceability_file(
        video_directory=video_directory,
        sheet_paths=sheet_paths,
        video_id=video_id,
        title=title,
        source_url=url,
        tile_width=tile_width,
        tile_height=tile_height,
        rows=rows,
        columns=columns,
        frame_count=frame_count,
        interval_seconds=interval_seconds,
    )
    metadata = {
        "status": "complete",
        "traceability_version": 3,
        "source_url": url,
        "video_id": video_id,
        "title": title,
        "upload_date": str(info.get("upload_date") or ""),
        "storyboard_format_id": str(storyboard.get("format_id") or "storyboard"),
        "sheet_count": saved,
        "tile_width": tile_width,
        "tile_height": tile_height,
        "rows": rows,
        "columns": columns,
        "thumbnail_count": indexed_frame_count,
        "interval_seconds": interval_seconds,
        "timestamp_basis": "zero-based frame index multiplied by YouTube storyboard interval",
        "frame_index_file": "frame_index.csv",
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    (video_directory / "video_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return BatchItemResult(
        index=index,
        url=url,
        video_id=video_id,
        title=title,
        status="downloaded",
        sheet_count=saved,
        frame_count=indexed_frame_count,
        tile_width=metadata["tile_width"],
        tile_height=metadata["tile_height"],
        interval_seconds=metadata["interval_seconds"],
        output_directory=video_directory.name,
        frame_index_file=f"{video_directory.name}/frame_index.csv",
        error="",
    )


def _write_traceability_file(
    *,
    video_directory: Path,
    sheet_paths: list[Path],
    video_id: str,
    title: str,
    source_url: str,
    tile_width: int,
    tile_height: int,
    rows: int,
    columns: int,
    frame_count: int,
    interval_seconds: float,
) -> int:
    """Write a tile-to-video/timestamp index without modifying any sprite sheet."""

    if min(tile_width, tile_height, rows, columns) <= 0:
        raise BatchStoryboardError("YouTube returned invalid storyboard tile dimensions.")

    # Version 1 created optional watermarked companion images. They were wholly
    # generated by this app and are removed during migration; original sheets
    # are never altered or deleted.
    for obsolete_sheet in video_directory.glob("indexed_sheet_*.jpg"):
        obsolete_sheet.unlink(missing_ok=True)

    records: list[dict[str, str | int]] = []
    capacity_per_sheet = rows * columns

    for sheet_number, sheet_path in enumerate(sheet_paths, start=1):
        sheet_start = (sheet_number - 1) * capacity_per_sheet
        sheet_frames = min(capacity_per_sheet, max(0, frame_count - sheet_start))
        for tile_index in range(sheet_frames):
            frame_index = sheet_start + tile_index
            row, column = divmod(tile_index, columns)
            x = column * tile_width
            y = row * tile_height

            timestamp_seconds, timestamp_label, whole_seconds = _frame_timestamp(
                frame_index, interval_seconds
            )
            timestamp_url = (
                f"https://www.youtube.com/watch?v={video_id}&t={whole_seconds}s"
                if whole_seconds is not None
                else ""
            )
            records.append(
                {
                    "video_id": video_id,
                    "title": title,
                    "source_url": source_url,
                    "video_directory": video_directory.name,
                    "frame_number": frame_index + 1,
                    "frame_index": frame_index,
                    "timestamp": timestamp_label,
                    "timestamp_seconds": timestamp_seconds,
                    "youtube_timestamp_url": timestamp_url,
                    "original_sheet": sheet_path.name,
                    "sheet_number": sheet_number,
                    "tile_number": tile_index + 1,
                    "row": row + 1,
                    "column": column + 1,
                    "x": x,
                    "y": y,
                    "width": tile_width,
                    "height": tile_height,
                }
            )

    index_file = video_directory / "frame_index.csv"
    with index_file.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FRAME_INDEX_FIELDS)
        writer.writeheader()
        writer.writerows(records)
    return len(records)


def _write_combined_frame_index(batch_directory: Path) -> Path:
    """Combine all per-video indexes into one batch-level lookup file."""

    combined_file = batch_directory / "all_frames.csv"
    with combined_file.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=FRAME_INDEX_FIELDS)
        writer.writeheader()
        for index_file in sorted(batch_directory.glob("*/frame_index.csv")):
            with index_file.open(encoding="utf-8-sig", newline="") as source:
                for row in csv.DictReader(source):
                    writer.writerow({field: row.get(field, "") for field in FRAME_INDEX_FIELDS})
    return combined_file


def _frame_timestamp(
    frame_index: int, interval_seconds: float
) -> tuple[str, str, int | None]:
    """Return precise decimal seconds, an HH:MM:SS.mmm label, and whole seconds."""

    if interval_seconds <= 0:
        return "", "", None
    try:
        seconds = Decimal(frame_index) * Decimal(str(interval_seconds))
    except InvalidOperation:
        return "", "", None
    seconds_text = format(seconds.quantize(Decimal("0.000000001")), "f")
    total_milliseconds = int(
        (seconds * Decimal(1000)).to_integral_value(rounding=ROUND_HALF_UP)
    )
    hours, remainder = divmod(total_milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    label = f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}.{milliseconds:03d}"
    return seconds_text, label, int(seconds)


def _write_batch_reports(
    batch_directory: Path,
    list_path: Path,
    results: list[BatchItemResult],
    total_links: int,
    batch_status: str,
) -> None:
    manifest_file = batch_directory / "batch_manifest.csv"
    fieldnames = list(asdict(results[0]).keys()) if results else list(BatchItemResult.__annotations__)
    with manifest_file.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(asdict(item) for item in results)

    failures = [item for item in results if item.status == "failed"]
    (batch_directory / "failed_videos.txt").write_text(
        "".join(f"{item.url}\t{item.error}\n" for item in failures), encoding="utf-8"
    )
    counts = {
        status: sum(item.status == status for item in results)
        for status in ("downloaded", "skipped", "failed")
    }
    metadata = {
        "status": batch_status,
        "source_list": str(list_path),
        "total_links": total_links,
        "processed_links": len(results),
        "counts": counts,
        "total_sheet_count": sum(item.sheet_count for item in results),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    (batch_directory / "batch_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _load_completed_videos(batch_directory: Path) -> dict[str, dict[str, Any]]:
    completed: dict[str, dict[str, Any]] = {}
    for metadata_path in batch_directory.glob("*/video_metadata.json"):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        video_id = str(metadata.get("video_id") or "")
        frame_index = metadata_path.parent / "frame_index.csv"
        traceability_complete = (
            metadata.get("traceability_version") == 3
            and frame_index.is_file()
        )
        if metadata.get("status") == "complete" and video_id and traceability_complete:
            metadata["directory_name"] = metadata_path.parent.name
            completed[video_id] = metadata
    return completed


def _skipped_result(
    index: int, url: str, metadata: dict[str, Any]
) -> BatchItemResult:
    return BatchItemResult(
        index=index,
        url=url,
        video_id=str(metadata.get("video_id") or ""),
        title=str(metadata.get("title") or ""),
        status="skipped",
        sheet_count=_positive_int(metadata.get("sheet_count")),
        frame_count=_positive_int(metadata.get("thumbnail_count")),
        tile_width=_positive_int(metadata.get("tile_width")),
        tile_height=_positive_int(metadata.get("tile_height")),
        interval_seconds=_positive_float(metadata.get("interval_seconds")),
        output_directory=str(metadata.get("directory_name") or ""),
        frame_index_file=f"{metadata.get('directory_name') or ''}/frame_index.csv",
        error="",
    )


def _batch_result(
    batch_directory: Path, total: int, results: list[BatchItemResult]
) -> BatchStoryboardResult:
    return BatchStoryboardResult(
        output_directory=batch_directory,
        total_links=total,
        downloaded_count=sum(item.status == "downloaded" for item in results),
        skipped_count=sum(item.status == "skipped" for item in results),
        failed_count=sum(item.status == "failed" for item in results),
        total_sheet_count=sum(item.sheet_count for item in results),
        manifest_file=batch_directory / "batch_manifest.csv",
        failures_file=batch_directory / "failed_videos.txt",
        combined_frame_index_file=batch_directory / "all_frames.csv",
    )


def _find_or_create_video_directory(
    batch_directory: Path, index: int, title: str, video_id: str
) -> Path:
    marker = f"[{video_id}]"
    for child in batch_directory.iterdir():
        if child.is_dir() and marker in child.name:
            return child
    directory = batch_directory / sanitize_filename(
        f"{index:05d} - {title} [{video_id}]", f"{index:05d} - {video_id}"
    )
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _download_bytes(url: str, headers: dict[str, str]) -> bytes:
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            request = Request(url, headers=headers)
            with urlopen(request, timeout=30) as response:
                declared_size = response.headers.get("Content-Length")
                if declared_size and int(declared_size) > 50 * 1024 * 1024:
                    raise BatchStoryboardError(
                        "A storyboard sheet was unexpectedly larger than 50 MB."
                    )
                data = response.read(50 * 1024 * 1024 + 1)
            if len(data) > 50 * 1024 * 1024:
                raise BatchStoryboardError(
                    "A storyboard sheet was unexpectedly larger than 50 MB."
                )
            return data
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(attempt)
    raise BatchStoryboardError(f"Could not download a storyboard sheet: {last_error}")


def _single_video_info(extracted: Any) -> dict[str, Any]:
    if not isinstance(extracted, dict):
        raise BatchStoryboardError("YouTube did not return video information.")
    if extracted.get("_type") in {"playlist", "multi_video"}:
        for entry in extracted.get("entries") or []:
            if isinstance(entry, dict):
                return entry
        raise BatchStoryboardError("The URL did not contain a video.")
    return extracted


def _video_id_from_url(url: str) -> str:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host == "youtu.be" or host.endswith(".youtu.be"):
        return parsed.path.strip("/").split("/", 1)[0]
    query_id = (parse_qs(parsed.query).get("v") or [""])[0]
    if query_id:
        return query_id
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) >= 2 and parts[0] in {"shorts", "live", "embed"}:
        return parts[1]
    return ""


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


def _raise_if_cancelled(
    cancel_event: threading.Event, batch_directory: Path | None = None
) -> None:
    if cancel_event.is_set():
        message = "Batch sprite-sheet download cancelled."
        if batch_directory:
            message += f" Progress was kept in {batch_directory}"
        raise BatchStoryboardCancelled(message)


def _unique_directory(candidate: Path) -> Path:
    if not candidate.exists():
        return candidate
    stem = candidate.name
    counter = 2
    while candidate.exists():
        candidate = candidate.parent / f"{stem} ({counter})"
        counter += 1
    return candidate


def _image_extension(image_format: str | None) -> str:
    return {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}.get(
        (image_format or "").upper(), "jpg"
    )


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


def _clean_error(error: Exception) -> str:
    message = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", str(error)).strip()
    return re.sub(r"^(?:ERROR:\s*)+", "", message) or error.__class__.__name__
