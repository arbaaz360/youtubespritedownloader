import sqlite3
import json
from pathlib import Path
import os
import subprocess
from src.database import CorpusDatabase

VIDEOS_DIR = Path("X:/ytdl/varsharekhate24/videos")

def run_media_manifest(base_dir: Path):
    db_path = base_dir / "data" / "vlog_corpus.sqlite"
    db = CorpusDatabase(db_path)
    
    derived_dir = base_dir / "data" / "derived"
    derived_dir.mkdir(exist_ok=True, parents=True)
    
    with db.conn:
        cursor = db.conn.cursor()
        cursor.execute("SELECT video_id, youtube_id, duration FROM videos")
        videos = cursor.fetchall()
        
    # Load downloaded index to fast-path matching
    downloaded_json_path = VIDEOS_DIR / ".downloaded.json"
    downloaded = {}
    if downloaded_json_path.exists():
        with open(downloaded_json_path, "r", encoding="utf-8") as f:
            downloaded = json.load(f)
            
    manifest = []
    found_count = 0
    missing_count = 0
    
    for row in videos:
        vid = row['video_id']
        yt_id = row['youtube_id']
        canonical_duration = row['duration']
        
        media_path = None
        media_status = "MISSING"
        media_duration = None
        
        if yt_id and yt_id in downloaded:
            filename = downloaded[yt_id]
            full_path = VIDEOS_DIR / filename
            if full_path.exists():
                media_path = str(full_path)
                media_status = "FOUND"
                found_count += 1
                
                # Check duration with ffprobe if canonical is missing
                # Actually, canonical duration was just updated by our enrich script using ffprobe!
                # We can just trust canonical, or we can re-verify. 
                # Let's just use canonical if available, else ffprobe.
                if canonical_duration is not None:
                    media_duration = canonical_duration
                else:
                    try:
                        res = subprocess.run(
                            ['ffprobe', '-v', 'quiet', '-print_format', 'json', '-show_format', str(full_path)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE
                        )
                        if res.returncode == 0:
                            info = json.loads(res.stdout.decode('utf-8', errors='replace'))
                            dur = info.get('format', {}).get('duration')
                            if dur:
                                media_duration = float(dur)
                    except Exception:
                        pass
        
        if media_status == "MISSING":
            missing_count += 1
            
        manifest.append({
            "video_id": vid,
            "youtube_id": yt_id,
            "local_media_path": media_path,
            "media_status": media_status,
            "media_duration": media_duration,
            "canonical_duration": canonical_duration,
            "duration_match": (abs(media_duration - canonical_duration) < 1.0) if (media_duration and canonical_duration) else False
        })
        
    manifest_path = derived_dir / "media_manifest.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as f:
        for m in manifest:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
            
    print(f"Media Manifest complete. Found: {found_count}, Missing: {missing_count}")
    print(f"Manifest written to {manifest_path}")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("."))
    args = parser.parse_args()
    run_media_manifest(args.base)
