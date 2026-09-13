"""
Enrich video metadata from local sources + YouTube page scrape.

Sources:
  title    -> .downloaded.json filename  (local, instant)
  duration -> ffprobe on local .mp4      (local, instant)
  channel  -> YouTube oEmbed API         (1 request, no auth)
  upload_date -> YouTube page HTML dateText  (1 request, no auth)
"""
import json, sys, re, subprocess, time, urllib.request
from pathlib import Path
from datetime import datetime
from src.database import CorpusDatabase

sys.stdout.reconfigure(encoding='utf-8')

VIDEOS_DIR = Path(r"X:\ytdl\varsharekhate24\videos")
DOWNLOADED_JSON = VIDEOS_DIR / ".downloaded.json"

def load_downloaded_index():
    """Returns {youtube_id: filename} from .downloaded.json"""
    with open(DOWNLOADED_JSON, 'r', encoding='utf-8') as f:
        return json.load(f)

def extract_title_from_filename(filename):
    """Extract title from 'Some Title [video_id].mp4'"""
    m = re.match(r'^(.*?)\s*\[[\w-]+\]\.mp4$', filename)
    return m.group(1).strip() if m else None

def get_duration_ffprobe(video_path):
    """Get duration in seconds via ffprobe."""
    try:
        result = subprocess.run(
            ['ffprobe', '-v', 'quiet', '-print_format', 'json', '-show_format', str(video_path)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30
        )
        if result.returncode == 0:
            info = json.loads(result.stdout.decode('utf-8', errors='replace'))
            dur = info.get('format', {}).get('duration')
            return float(dur) if dur else None
    except Exception:
        pass
    return None

def get_channel_oembed(youtube_id):
    """Get channel name from YouTube oEmbed."""
    url = f"https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v={youtube_id}&format=json"
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode('utf-8'))
            return data.get('author_name')
    except Exception:
        return None

def get_upload_date_scrape(youtube_id):
    """Scrape upload date from YouTube page HTML."""
    url = f'https://www.youtube.com/watch?v={youtube_id}'
    try:
        req = urllib.request.Request(url, headers={
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Accept-Language': 'en-US,en;q=0.9'
        })
        with urllib.request.urlopen(req, timeout=15) as resp:
            html = resp.read().decode('utf-8', errors='replace')
        
        # dateText is the most reliable field in the initial page data
        matches = re.findall(r'"dateText"\s*:\s*\{[^}]*"simpleText"\s*:\s*"([^"]+)"', html)
        if matches:
            raw_date = matches[0]  # e.g. "Aug 5, 2026" or "Jul 29, 2026"
            try:
                dt = datetime.strptime(raw_date, "%b %d, %Y")
                return dt.strftime("%Y-%m-%d")
            except ValueError:
                # Try alternative formats
                for fmt in ["%B %d, %Y", "%d %b %Y", "%d %B %Y"]:
                    try:
                        dt = datetime.strptime(raw_date, fmt)
                        return dt.strftime("%Y-%m-%d")
                    except ValueError:
                        continue
                # Return raw if parsing fails
                return raw_date
    except Exception:
        pass
    return None

def run(base_dir: Path):
    db_path = base_dir / "data" / "vlog_corpus.sqlite"
    db = CorpusDatabase(db_path)
    
    # Load filename index
    downloaded = load_downloaded_index()
    
    cursor = db.conn.cursor()
    cursor.execute("SELECT video_id, youtube_id FROM videos")
    videos = cursor.fetchall()
    
    total = len(videos)
    print(f"Enriching {total} videos...")
    
    # Get channel once (all videos are from the same channel)
    sample_id = None
    for v in videos:
        if v['youtube_id']:
            sample_id = v['youtube_id']
            break
    channel = get_channel_oembed(sample_id) if sample_id else None
    print(f"Channel (from oEmbed): {channel}")
    
    success = 0
    errors = []
    
    for i, row in enumerate(videos):
        vid_id = row['video_id']
        yt_id = row['youtube_id']
        
        title = None
        duration = None
        upload_date = None
        
        # 1. Title + duration from local files
        if yt_id and yt_id in downloaded:
            filename = downloaded[yt_id]
            title = extract_title_from_filename(filename)
            
            video_path = VIDEOS_DIR / filename
            if video_path.exists():
                duration = get_duration_ffprobe(video_path)
        
        # 2. Upload date from YouTube page scrape
        if yt_id:
            upload_date = get_upload_date_scrape(yt_id)
            time.sleep(0.3)  # Rate limit
        
        # 3. Update database
        if title or upload_date or duration:
            cursor.execute('''
                UPDATE videos 
                SET title = COALESCE(?, title),
                    upload_date = COALESCE(?, upload_date),
                    duration = COALESCE(?, duration),
                    channel = COALESCE(?, channel),
                    metadata_source = 'local+scrape',
                    metadata_fetched_at = ?
                WHERE video_id = ?
            ''', (title, upload_date, duration, channel,
                  datetime.utcnow().isoformat() + "Z", vid_id))
            db.conn.commit()
            success += 1
        else:
            errors.append(vid_id)
        
        if (i + 1) % 20 == 0:
            print(f"  Processed {i+1}/{total} (success={success}, errors={len(errors)})")
    
    print(f"\nDone. {success}/{total} enriched, {len(errors)} failed.")
    if errors:
        print(f"Failed IDs: {errors[:20]}{'...' if len(errors) > 20 else ''}")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("."))
    args = parser.parse_args()
    run(args.base)
