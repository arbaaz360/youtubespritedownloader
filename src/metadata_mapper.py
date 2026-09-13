from pathlib import Path
import subprocess
import json
from src.schema import VideoMetadata, TranscriptStatus
from datetime import datetime

def map_video_metadata(file_path: Path) -> VideoMetadata:
    # The filename contains the video ID, sometimes prefixed with an underscore
    stem = file_path.stem
    
    youtube_id = None
    if len(stem) == 11:
        youtube_id = stem
    elif stem.startswith('_') and len(stem) == 12:
        youtube_id = stem[1:]
        
    video_id = stem
    
    return VideoMetadata(
        video_id=video_id,
        youtube_id=youtube_id,
        youtube_url=f"https://www.youtube.com/watch?v={youtube_id}" if youtube_id else None,
        title=None,
        upload_date=None,
        duration=None,
        channel=None,
        source_filename=file_path.name,
        transcript_status=TranscriptStatus.UNKNOWN,
        segment_count=0,
        metadata_source=None,
        metadata_fetched_at=None
    )

def enrich_metadata(video: VideoMetadata) -> VideoMetadata:
    if not video.youtube_id:
        return video
        
    try:
        result = subprocess.run(
            ["yt-dlp", "--dump-json", "--no-playlist", f"https://www.youtube.com/watch?v={video.youtube_id}"],
            capture_output=True,
            text=True,
            check=True
        )
        data = json.loads(result.stdout)
        
        upload_date = data.get("upload_date")
        if upload_date and len(upload_date) == 8:
            # YYYYMMDD to YYYY-MM-DD
            upload_date = f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:8]}"
            
        video.title = data.get("title")
        video.upload_date = upload_date
        video.duration = data.get("duration")
        video.channel = data.get("uploader")
        video.metadata_source = "yt-dlp"
        video.metadata_fetched_at = datetime.utcnow().isoformat() + "Z"
        
    except Exception as e:
        # On failure, leave as is but record failure in some way if needed
        pass
        
    return video
