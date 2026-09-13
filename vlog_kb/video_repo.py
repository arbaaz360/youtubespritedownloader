import os
import re
import json
import hashlib
import logging
import subprocess
from pathlib import Path
from typing import Generator

from .config import cfg
from .database import get_db_connection

logger = logging.getLogger(__name__)

SUPPORTED_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v"}

def quick_hash(filepath: Path) -> str:
    """Generates a fast hash based on file size and first/last 1MB of the file."""
    try:
        file_size = filepath.stat().st_size
        h = hashlib.blake2b()
        h.update(str(file_size).encode())
        
        chunk_size = 1024 * 1024  # 1MB
        with open(filepath, "rb") as f:
            head = f.read(chunk_size)
            h.update(head)
            if file_size > chunk_size:
                f.seek(max(0, file_size - chunk_size))
                tail = f.read(chunk_size)
                h.update(tail)
        return h.hexdigest()
    except Exception as e:
        logger.error(f"Error hashing {filepath}: {e}")
        return ""

def extract_youtube_id(filename: str) -> str | None:
    """Extract YouTube ID from filename patterns like '... [VIDEO_ID].mp4'."""
    match = re.search(r'\[([a-zA-Z0-9_-]{11})\](?:\.[a-z0-9]+)$', filename)
    if match:
        return match.group(1)
    return None

def get_video_duration(filepath: Path) -> float:
    """Uses ffprobe to get video duration in seconds."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(filepath)
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return float(result.stdout.strip())
    except Exception as e:
        logger.error(f"Failed to get duration for {filepath}: {e}")
        return 0.0

def scan_directory(directory: Path) -> Generator[Path, None, None]:
    for entry in directory.rglob("*"):
        if entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTS:
            yield entry

def inventory_videos():
    """Scans the source directory and populates the SQLite DB."""
    source_dir = cfg.paths.videos
    logger.info(f"Starting inventory scan in {source_dir}")
    
    with get_db_connection() as conn:
        for filepath in scan_directory(source_dir):
            file_hash = quick_hash(filepath)
            
            # Check if we already have it and the hash hasn't changed
            cursor = conn.execute(
                "SELECT file_hash FROM videos WHERE filepath = ?", 
                (str(filepath),)
            )
            row = cursor.fetchone()
            
            if row:
                if row["file_hash"] == file_hash:
                    continue  # Already inventoried and unchanged
                else:
                    logger.info(f"File changed: {filepath.name}")
                    
            filename = filepath.name
            youtube_id = extract_youtube_id(filename)
            duration = get_video_duration(filepath)
            
            # Using youtube_id as video_id if available, else a hash
            video_id = youtube_id if youtube_id else file_hash[:16]
            file_size = filepath.stat().st_size
            mtime = filepath.stat().st_mtime
            upload_date = None # Could extract from mtime or filename if needed
            
            conn.execute("""
                INSERT INTO videos 
                (video_id, filename, filepath, file_hash, file_size, duration, youtube_id, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'DISCOVERED')
                ON CONFLICT(video_id) DO UPDATE SET
                    filepath=excluded.filepath,
                    file_hash=excluded.file_hash,
                    file_size=excluded.file_size,
                    duration=excluded.duration
            """, (video_id, filename, str(filepath), file_hash, file_size, duration, youtube_id))
            
            logger.info(f"Inventoried: {video_id} - {filename} ({duration:.2f}s)")
        
        conn.commit()
    logger.info("Inventory scan complete.")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    inventory_videos()