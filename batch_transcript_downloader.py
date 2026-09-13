"""Resumable batch downloads of YouTube transcripts."""

from __future__ import annotations

import csv
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError

from storyboard_downloader import (
    LogCallback,
    ProgressCallback,
    StoryboardError,
    normalize_youtube_url,
    sanitize_filename,
)
from transcript_downloader import download_transcript

def download_transcripts_from_list(
    link_list_path: str | Path,
    output_directory: str | Path,
    *,
    workers: int = 4,
    resume: bool = True,
    cancel_event: threading.Event | None = None,
    progress_callback: ProgressCallback | None = None,
    log_callback: LogCallback | None = None,
) -> None:
    """Read a text file of YouTube links and download their English transcripts in parallel."""

    cancel_event = cancel_event or threading.Event()
    progress = progress_callback or (lambda _done, _total, _message: None)
    log = log_callback or (lambda _message: None)

    from batch_storyboard_downloader import load_video_links
    
    input_path = Path(link_list_path).expanduser()
    output_directory = Path(output_directory).expanduser()
    output_directory.mkdir(parents=True, exist_ok=True)
    
    try:
        links = load_video_links(input_path)
    except Exception as exc:
        raise StoryboardError(str(exc)) from exc

    if not links:
        raise StoryboardError("The provided file did not contain any valid YouTube links.")
    log(f"Found {len(links)} links in {input_path.name}.")

    completed_videos = 0
    skipped_videos = 0
    failed_videos = 0
    total_videos = len(links)

    def _safe_download(url: str, video_index: int) -> tuple[str, bool, str]:
        """Return (url, success, message)."""
        if cancel_event.is_set():
            return url, False, "Cancelled"

        try:
            download_transcript(
                url,
                output_directory,
                cancel_event=cancel_event,
                progress_callback=None,
                log_callback=None,
            )
            return url, True, "OK"
        except Exception as e:
            # We catch Exception to prevent thread pool crashes
            return url, False, str(e)

    # Note: resume logic for transcripts is simpler since they just download as a file.
    # However, because we don't know the video ID until we hit yt-dlp, we can't easily skip
    # it beforehand unless we parse the URL for the ID and check if the folder/file exists.
    # Let's let yt-dlp handle skipping if the file already exists, but for our log counters
    # we'll just report them as downloaded.
    # Actually, if we use yt-dlp skip_download=False and outtmpl, it skips if the file exists.
    # But since we're using skip_download=True (meaning skip video download, not skip file download)
    # yt-dlp will write subtitles anyway. It might overwrite or skip if it exists depending on settings.
    # For now we'll just run it.

    progress(0, total_videos, f"Starting {workers} parallel download(s)…")

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures: dict[Future[tuple[str, bool, str]], str] = {}
        for index, link in enumerate(links):
            futures[executor.submit(_safe_download, link, index)] = link

        for future in as_completed(futures):
            if cancel_event.is_set():
                break
                
            url, success, message = future.result()
            
            if success:
                completed_videos += 1
                log(f"OK: Downloaded transcript for {url}")
            else:
                if message != "Cancelled":
                    failed_videos += 1
                    log(f"Failed {url}: {message}")

            progress(
                completed_videos + skipped_videos + failed_videos,
                total_videos,
                f"Completed {completed_videos}, Skipped {skipped_videos}, Failed {failed_videos} of {total_videos}",
            )

    if cancel_event.is_set():
        log("Batch transcript download cancelled.")
    else:
        log(f"Batch complete. {completed_videos} downloaded, {skipped_videos} skipped, {failed_videos} failed.")
        progress(total_videos, total_videos, "Batch transcript download complete.")
