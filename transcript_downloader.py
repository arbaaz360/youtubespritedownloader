"""Download YouTube video transcripts via yt-dlp."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from yt_dlp import YoutubeDL
from yt_dlp.utils import DownloadError

from storyboard_downloader import (
    LogCallback,
    ProgressCallback,
    StoryboardError,
    _YtDlpLogger,
    _find_deno_runtime,
    _friendly_download_error,
    _raise_if_cancelled,
    _single_video_info,
    normalize_youtube_url,
    sanitize_filename,
)

def download_transcript(
    url: str,
    output_root: str | Path,
    *,
    cancel_event: threading.Event | None = None,
    progress_callback: ProgressCallback | None = None,
    log_callback: LogCallback | None = None,
) -> Path:
    """Download the English transcript/subtitles for a YouTube video using yt-dlp."""

    normalized_url = normalize_youtube_url(url)
    output_root = Path(output_root).expanduser()
    cancel_event = cancel_event or threading.Event()
    progress = progress_callback or (lambda _done, _total, _message: None)
    log = log_callback or (lambda _message: None)

    _raise_if_cancelled(cancel_event)
    progress(0, 0, "Reading video information…")
    log("Reading video information from YouTube…")

    ydl_options_info: dict[str, Any] = {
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
        ydl_options_info["js_runtimes"] = {"deno": {"path": deno_path}}
        log("Using the bundled Deno runtime for YouTube extraction.")

    # 1. Fetch info to get the video ID and title for the folder
    try:
        with YoutubeDL(ydl_options_info) as ydl:
            extracted = ydl.extract_info(normalized_url, download=False)
    except DownloadError as exc:
        raise StoryboardError(_friendly_download_error(str(exc))) from exc

    _raise_if_cancelled(cancel_event)
    info = _single_video_info(extracted)
    title = str(info.get("title") or "YouTube video")
    video_id = str(info.get("id") or "unknown")

    output_root.mkdir(parents=True, exist_ok=True)
    
    # We'll save it inside a folder named after the video, like storyboards do
    safe_title = sanitize_filename(title)
    folder_name = f"{safe_title} [{video_id}]"
    output_directory = output_root / folder_name
    output_directory.mkdir(parents=True, exist_ok=True)
    
    outtmpl = str(output_directory / f"{safe_title} [%(id)s].%(ext)s")

    ydl_options_download: dict[str, Any] = {
        **ydl_options_info,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "skip_download": True,
        "subtitleslangs": ["en"],
        "outtmpl": outtmpl,
    }

    progress(0, 0, "Downloading transcripts…")
    log(f"Downloading English transcripts for {video_id}…")

    try:
        with YoutubeDL(ydl_options_download) as ydl:
            ydl.download([normalized_url])
    except DownloadError as exc:
        raise StoryboardError(_friendly_download_error(str(exc))) from exc

    _raise_if_cancelled(cancel_event)
    
    vtt_files = list(output_directory.glob("*.vtt"))
    if not vtt_files:
        try:
            output_directory.rmdir()
        except OSError:
            pass
        raise StoryboardError("No English transcript found, or YouTube blocked the request (HTTP 429).")

    progress(1, 1, "Finished downloading transcript.")
    log(f"Saved transcript for {video_id}.")
    
    return output_directory
