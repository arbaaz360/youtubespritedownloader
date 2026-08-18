#!/usr/bin/env python3
import argparse
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

# Add parent directory to sys.path to import person_extractor
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from person_extractor.cleavage import CleavageDetector, CleavageConfig
from person_extractor.proposals import NudeNetOnnx, resolve_model
from person_extractor.cleavage import CleavageHead, ClipEmbedder, LLMCleavageHead

def generate_html(matches, output_path):
    # Group by video_id
    grouped_matches = defaultdict(list)
    for m in matches:
        grouped_matches[m['video_id']].append(m)

    # Sort each group by timestamp (extracted from t=XXXs)
    for vid in grouped_matches:
        try:
            grouped_matches[vid].sort(key=lambda m: int(re.search(r't=(\d+)s', m['timestamp_url']).group(1)))
        except:
            pass

    html = """<!DOCTYPE html>
<html>
<head>
<style>
body { font-family: sans-serif; background: #121212; color: #fff; padding: 20px; }
.grid { display: flex; flex-wrap: wrap; gap: 20px; margin-bottom: 40px; }
.card { background: #1e1e1e; border: 1px solid #333; border-radius: 8px; padding: 10px; width: 340px; transition: opacity 0.2s; }
.card img { max-width: 100%; border-radius: 4px; }
.score { font-size: 1.1em; font-weight: bold; color: #ff4757; margin: 10px 0 5px 0; }
.prominence { font-size: 0.9em; color: #00e676; margin-bottom: 10px; font-weight: bold; }
a { color: #1e90ff; text-decoration: none; word-wrap: break-word; }
a:hover { text-decoration: underline; }
h2 { border-bottom: 1px solid #333; padding-bottom: 10px; margin-top: 40px; }
.controls { background: #1e1e1e; padding: 15px; border-radius: 8px; margin-bottom: 20px; display: flex; align-items: center; gap: 15px; }
input[type=range] { width: 300px; }
.hidden { display: none !important; }
</style>
</head>
<body>
<h1>Local Video Cleavage Detection</h1>
<p>Total matches found: <span id="matchCount">{count}</span> / {count}</p>
<div class="controls" style="flex-wrap: wrap;">
    <label for="promSlider">Min Prominence:</label>
    <input type="range" id="promSlider" min="0" max="25" step="0.5" value="0">
    <span id="promValue">0.0%</span>
    
__LLM_FILTERS_OPEN__    <label for="visFilter" style="margin-left:20px;">Visibility:</label>
    <select id="visFilter">
        <option value="any">Any</option>
        <option value="high">High</option>
        <option value="medium">Medium</option>
        <option value="low">Low</option>
        <option value="none">None</option>
    </select>
    
    <label for="scaleFilter" style="margin-left:20px;">Shot Scale:</label>
    <select id="scaleFilter">
        <option value="any">Any</option>
        <option value="close-up">Close-up</option>
        <option value="medium">Medium</option>
        <option value="wide">Wide</option>
    </select>__LLM_FILTERS_CLOSE__
</div>
"""
    for video_id, video_matches in grouped_matches.items():
        html += f'<div class="video-group" id="group_{video_id}">\n'
        html += f'<h2>Video: {video_id}</h2>\n'
        html += '<div class="grid">\n'
        for match in video_matches:
            score = match['score']
            prom = match['prominence']
            ts_text = match['timestamp_text']
            img_path = match['crop_path']
            vis = match.get('visibility', 'unknown')
            scale = match.get('shot_scale', 'unknown')
            html += f"""
<div class="card" data-prom="{prom}" data-vis="{vis}" data-scale="{scale}">
    <img src="{img_path}" alt="crop" loading="lazy">
    <div class="score">Score: {score:.3f}</div>
    <div class="prominence">Prominence: {prom:.1f}%</div>
    <div style="font-size:0.85em; color:#aaa;">Vis: {vis} | Scale: {scale}</div>
    <div style="margin-top: 5px; color: #aaa;">Timestamp: {ts_text}</div>
</div>
"""
        html += '</div></div>\n'
        
    html += """
<script>
const slider = document.getElementById('promSlider');
const display = document.getElementById('promValue');
const visFilter = document.getElementById('visFilter');
const scaleFilter = document.getElementById('scaleFilter');
const countDisplay = document.getElementById('matchCount');
const cards = document.querySelectorAll('.card');
const groups = document.querySelectorAll('.video-group');

function updateFilters() {
    const minProm = parseFloat(slider.value);
    display.textContent = minProm.toFixed(1) + '%';
    const reqVis = visFilter.value;
    const reqScale = scaleFilter.value;
    
    let visibleCount = 0;
    
    cards.forEach(card => {
        const prom = parseFloat(card.getAttribute('data-prom'));
        const vis = card.getAttribute('data-vis');
        const scale = card.getAttribute('data-scale');
        
        let show = prom >= minProm;
        if (reqVis !== 'any' && vis !== reqVis) show = false;
        if (reqScale !== 'any' && scale !== reqScale) show = false;
        
        if (show) {
            card.classList.remove('hidden');
            visibleCount++;
        } else {
            card.classList.add('hidden');
        }
    });
    
    countDisplay.textContent = visibleCount;
    
    groups.forEach(group => {
        const visibleCards = group.querySelectorAll('.card:not(.hidden)');
        if (visibleCards.length === 0) {
            group.classList.add('hidden');
        } else {
            group.classList.remove('hidden');
        }
    });
}

slider.addEventListener('input', updateFilters);
visFilter.addEventListener('change', updateFilters);
scaleFilter.addEventListener('change', updateFilters);
</script>
</body></html>
"""
    # visibility / shot_scale are only populated by the Vision LLM head. With the
    # trained head they are all "unknown", so any filter choice but "Any" hides
    # every card -- the control looks broken because it is inert.
    has_llm_metadata = any(m.get("visibility", "unknown") != "unknown" for m in matches)
    if has_llm_metadata:
        html = html.replace("__LLM_FILTERS_OPEN__", "").replace("__LLM_FILTERS_CLOSE__", "")
    else:
        start = html.index("__LLM_FILTERS_OPEN__")
        end = html.index("__LLM_FILTERS_CLOSE__") + len("__LLM_FILTERS_CLOSE__")
        html = html[:start] + html[end:]
        html = html.replace("const visFilter = document.getElementById('visFilter');",
                            "const visFilter = null;")
        html = html.replace("const scaleFilter = document.getElementById('scaleFilter');",
                            "const scaleFilter = null;")
        html = html.replace("const reqVis = visFilter.value;", "const reqVis = 'any';")
        html = html.replace("const reqScale = scaleFilter.value;", "const reqScale = 'any';")
        html = html.replace("visFilter.addEventListener('change', updateFilters);", "")
        html = html.replace("scaleFilter.addEventListener('change', updateFilters);", "")
    output_path.write_text(html.replace("{count}", str(len(matches))), encoding="utf-8")


def select_top_scenes(matches, max_results, gap=10, per_scene=3):
    """Return about `max_results` frames, taken from the best-scoring scenes.

    The number means *frames returned*, because that is what the user counts in
    the gallery. It was previously a scene count, so asking for 20 produced 53
    frames and looked like the control did nothing.

    A fixed threshold means something different in every video: on the same head,
    0.55 gave 100% precision / 17% recall on one clip and found nothing at all on
    another. The score ranks well (AUC 0.72-0.84) but is not calibrated across
    content, so "the best N moments" is answerable where "everything above 0.55"
    is not.

    Frames within `gap` seconds form one scene, scored by its best frame; scenes
    are ranked, the top N kept, each scene's frames left in time order.
    """

    if not max_results or len(matches) <= max_results:
        return matches
    ordered = sorted(matches, key=lambda m: m["seconds"])
    scenes, current = [], [ordered[0]]
    for previous, item in zip(ordered, ordered[1:]):
        if item["seconds"] - previous["seconds"] > gap:
            scenes.append(current); current = []
        current.append(item)
    scenes.append(current)
    scenes.sort(key=lambda sc: max(m["score"] for m in sc), reverse=True)

    def thin(scene):
        """Cap frames per scene.

        Continuous content (a livestream, a single long take) has almost no
        gaps, so every match lands in one enormous "scene" and capping scenes
        alone bounds nothing -- a 46 minute stream collapsed to 4 scenes and
        2225 frames. Take the best few, spread across the scene rather than
        clustered on one instant.
        """

        if len(scene) <= per_scene:
            return scene
        step = len(scene) / per_scene
        picked = [max(scene[int(i * step):max(int(i * step) + 1, int((i + 1) * step))],
                      key=lambda m: m["score"]) for i in range(per_scene)]
        return picked

    # Spend the frame budget over the best scenes. Prefer breadth: take at most
    # `per_scene` from each until the budget runs out, so a scene-rich film
    # shows many moments, while a single-scene livestream still gets the whole
    # budget spread across it rather than 3 frames.
    wanted = max(1, max_results // max(1, per_scene))
    chosen = scenes[:wanted] if len(scenes) > wanted else scenes
    per_scene = max(1, max_results // max(1, len(chosen)))
    kept = [m for sc in chosen for m in thin(sc)]
    kept.sort(key=lambda m: m["seconds"])
    print(f"Kept {len(kept)} of {len(matches)} frames: best {len(chosen)} of "
          f"{len(scenes)} scenes, up to {per_scene} frames each.")
    return kept


def main():
    parser = argparse.ArgumentParser(description="Run cleavage detection on local videos.")
    parser.add_argument("--video", action="append", required=True, help="List of video files to process")
    parser.add_argument("--output", required=True, help="Directory to save output HTML and images")
    parser.add_argument("--threshold", type=float, default=0.55, help="Minimum detection score")
    parser.add_argument("--extract-fps", type=float, default=1.0, help="Frames to extract per second of video (default 1.0)")
    parser.add_argument("--top-scenes", "--max-results", type=int, default=0, dest="top_scenes",
                        help="approximate number of frames to return, taken from the "
                             "best-scoring scenes; 0 = use --threshold instead")
    parser.add_argument("--per-scene", type=int, default=3,
                        help="max frames kept per scene; bounds output on continuous content")
    parser.add_argument("--scene-gap", type=int, default=10,
                        help="seconds of separation that starts a new scene")
    parser.add_argument("--head", default="/work/models/cleavage_head.json",
                        help="trained stage-3 head to score with")
    parser.add_argument("--use-llm", action="store_true", help="Use Vision LLM for cleavage scoring")
    parser.add_argument("--llm-endpoint", type=str, default="http://host.docker.internal:1234/v1/chat/completions")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = CleavageConfig(
        device="cuda",
        head_path=args.head,
        proposal_model="640m"
    )
    
    proposal_path, proposal_size = resolve_model("640m", None)
    proposal_detector = NudeNetOnnx(
        proposal_path, proposal_size, "cuda",
        score_threshold=0.10
    )
    
    if args.use_llm:
        head = LLMCleavageHead(endpoint_url=args.llm_endpoint)
        embedder = None
    else:
        head = CleavageHead.load(config.head_path)
        embedder = ClipEmbedder(None, "cuda")
    
    detector = CleavageDetector(config, proposal_detector, embedder, head)
    print("Starting detector (models loaded)...")

    matches = []
    missing_videos = []

    # --top-scenes ranks whatever was collected, so the threshold must not also
    # gate it. The head is not calibrated across videos -- a real moment scores
    # 0.15 in one file and 0.9 in another -- so collect nearly everything and
    # let the ranking decide what survives.
    collect_floor = 0.01 if args.top_scenes else args.threshold
    if args.top_scenes:
        print(f"--top-scenes {args.top_scenes}: ignoring --threshold, collecting "
              f"from {collect_floor} and keeping the best scenes.")
    batch_size = 32 # Local videos use high-res frames, use smaller batch to avoid OOM
    
    batch_crops = []
    batch_meta = []

    def process_batch():
        nonlocal batch_crops, batch_meta, matches
        if not batch_crops:
            return
        
        detections = detector.score_frames(batch_crops)
        
        for idx, result in enumerate(detections):
            score = result.score
            if score >= collect_floor:
                meta = batch_meta[idx]
                roi = result.roi
                
                # Calculate prominence
                if roi:
                    x0, y0, x1, y1 = roi
                    roi_area = (x1 - x0) * (y1 - y0)
                    h, w = batch_crops[idx].shape[:2]
                    frame_area = h * w
                    prominence = (roi_area / frame_area) * 100
                else:
                    prominence = 0.0

                crop_name = f"match_{len(matches):05d}.jpg"
                crop_path = output_dir / crop_name
                cv2.imwrite(str(crop_path), batch_crops[idx])
                
                secs = meta['seconds']
                mins = secs // 60
                rem_secs = secs % 60
                ts_text = f"{mins:02d}:{rem_secs:02d}"

                matches.append({
                    'score': score,
                    'prominence': prominence,
                    'visibility': result.prominence.get('visibility', 'unknown') if result.prominence else 'unknown',
                    'shot_scale': result.prominence.get('shot_scale', 'unknown') if result.prominence else 'unknown',
                    'seconds': secs,
                    'timestamp_url': f"t={secs}s",
                    'timestamp_text': ts_text,
                    'video_id': meta['video_id'],
                    'crop_path': crop_name
                })

        batch_crops.clear()
        batch_meta.clear()

    for video_path_str in args.video:
        # Tolerate paths pasted with surrounding quotes: a quoted string is not
        # absolute, so it silently resolves against the working directory and
        # the file is never found.
        video_path = Path(video_path_str.strip().strip('"').strip("'"))
        if not video_path.exists():
            print(f"Warning: {video_path} not found, skipping.")
            missing_videos.append(str(video_path))
            continue
            
        print(f"Processing video: {video_path.name}")
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"Error opening video {video_path.name}")
            continue
            
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0 # fallback
            
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = int(frame_count / fps)
        
        extract_fps = max(0.1, args.extract_fps)
        stride = max(1, int(fps / extract_fps))
        print(f"Duration: {duration} seconds. Target FPS: {extract_fps} (stride={stride} frames).")
        
        frame_idx = 0
        while True:
            # cap.read() is grab() + retrieve(), and retrieve() is the expensive
            # half: a full BGR conversion and a ~6 MB copy into Python. At 1 fps
            # from 24 fps we were paying that for 23 frames out of 24 and then
            # discarding them. Measured on a 1080p file: 249 fps -> 1732 fps.
            if frame_idx % stride != 0:
                if not cap.grab():
                    break
                frame_idx += 1
                continue

            ret, frame = cap.read()
            if not ret:
                break

            seconds = int(frame_idx / fps)

            # Pass the full-resolution frame. Downscaling the whole frame here breaks NudeNet
            # object detection and ruins the crop quality for the Vision LLM.
            batch_crops.append(frame)
            batch_meta.append({
                'video_id': video_path.name,
                'seconds': seconds
            })

            if len(batch_crops) >= batch_size:
                process_batch()

            frame_idx += 1
            if frame_idx % (int(fps) * 5) == 0:
                print(f"Read {frame_idx} frames ({int(frame_idx/fps)}s / {duration}s)")
                
        cap.release()

    process_batch()
    
    # A run where no video ever opened is a failure, not an empty result. It
    # previously printed "Found 0 matches", wrote an empty gallery and exited 0,
    # which reads exactly like "the detector found nothing in your video".
    if missing_videos and not matches:
        raise SystemExit(
            "No video could be opened, so nothing was scanned: "
            + "; ".join(missing_videos)
            + "  (a path wrapped in quotes is the usual cause)")

    print(f"\nProcessing complete. Found {len(matches)} matches.")
    
    if args.top_scenes:
        keep = select_top_scenes(matches, args.top_scenes, args.scene_gap, args.per_scene)
        dropped = {m["crop_path"] for m in matches} - {m["crop_path"] for m in keep}
        for name in dropped:
            (output_dir / name).unlink(missing_ok=True)
        matches = keep

    html_path = output_dir / "grouped_gallery.html"
    generate_html(matches, html_path)
    print(f"Saved gallery to {html_path}")

if __name__ == "__main__":
    main()
