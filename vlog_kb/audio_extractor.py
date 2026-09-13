import os
import logging
import subprocess
from pathlib import Path

from .config import cfg

logger = logging.getLogger(__name__)

def extract_audio(video_filepath: str, video_id: str) -> Path | None:
    """
    Extracts audio from a video file into 16kHz mono 16-bit PCM WAV.
    Returns the path to the extracted audio file, or None if failed.
    """
    cache_dir = cfg.paths.workspace / "audio_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    out_wav = cache_dir / f"{video_id}.wav"
    
    # If it already exists and is not empty, skip extraction
    if out_wav.exists() and out_wav.stat().st_size > 1024:
        logger.info(f"Audio cache hit for {video_id}")
        return out_wav
        
    logger.info(f"Extracting audio for {video_id} -> {out_wav}")
    
    # -vn: no video
    # -ac 1: mono
    # -ar 16000: 16kHz sample rate (Whisper standard)
    # -c:a pcm_s16le: 16-bit little-endian PCM
    cmd = [
        "ffmpeg",
        "-y",
        "-i", video_filepath,
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(out_wav)
    ]
    
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return out_wav
    except subprocess.CalledProcessError as e:
        logger.error(f"FFmpeg extraction failed for {video_id}: {e}")
        if out_wav.exists():
            out_wav.unlink()
        return None

def cleanup_audio(video_id: str) -> None:
    """Deletes the cached audio file to save disk space."""
    out_wav = cfg.paths.workspace / "audio_cache" / f"{video_id}.wav"
    if out_wav.exists():
        try:
            out_wav.unlink()
            logger.info(f"Cleaned up audio cache for {video_id}")
        except Exception as e:
            logger.warning(f"Could not clean up audio cache for {video_id}: {e}")