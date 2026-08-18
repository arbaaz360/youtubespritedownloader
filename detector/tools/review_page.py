#!/usr/bin/env python3
"""Turn a scan's output into a page you can actually label.

``detect_cleavage_local.py`` writes ``grouped_gallery.html``, which is a viewer:
filter sliders, no verdicts, no export. This emits the labelling counterpart --
Yes/No/Skip per card and a ``labels.json`` download in the shape
``build_dataset.py`` and ``train_head.py`` already consume.

It also thins near-duplicates. A 25-second shot at 2 fps yields 50 nearly
identical frames; labelling all 50 is wasted effort, and feeding all 50 to the
trainer lets the longest shots dominate the fit. Frames are grouped into scenes
by time gap and only a few evenly-spaced representatives per scene are kept.

    python tools/review_page.py --scan <dir> --out <dir> --per-scene 3
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import re
from pathlib import Path

import cv2

logger = logging.getLogger("review_page")


def read_gallery(path: Path) -> list[dict]:
    html = path.read_text(encoding="utf-8", errors="replace")
    pattern = re.compile(
        r'data-prom="([0-9.]+)"[^>]*>\s*<img src="([^"]+)".*?Score: ([0-9.]+).*?Timestamp: ([0-9:]+)',
        re.S,
    )
    out = []
    for prominence, src, score, stamp in pattern.findall(html):
        minutes, seconds = stamp.split(":")
        out.append({
            "image": src,
            "score": float(score),
            "prominence": float(prominence),
            "seconds": int(minutes) * 60 + int(seconds),
            "timestamp": stamp,
        })
    out.sort(key=lambda r: r["seconds"])
    return out


def thin(records: list[dict], gap: int, per_scene: int) -> list[dict]:
    """Keep a few evenly spaced frames per scene, preferring higher scores."""

    scenes: list[list[dict]] = [[]]
    for record in records:
        if scenes[-1] and record["seconds"] - scenes[-1][-1]["seconds"] > gap:
            scenes.append([])
        scenes[-1].append(record)
    scenes = [s for s in scenes if s]

    kept = []
    for index, scene in enumerate(scenes):
        if len(scene) <= per_scene:
            chosen = scene
        else:
            # Evenly spaced across the shot rather than top-N by score: the
            # whole point is to sample the scene, and the top scores cluster
            # on adjacent frames.
            step = len(scene) / per_scene
            chosen = [max(scene[int(i * step):max(int(i * step) + 1, int((i + 1) * step))],
                          key=lambda r: r["score"]) for i in range(per_scene)]
        for record in chosen:
            record["scene"] = index
            record["scene_size"] = len(scene)
            record["scene_span"] = f"{scene[0]['timestamp']}-{scene[-1]['timestamp']}"
        kept.extend(chosen)
    logger.info("%d frames -> %d scenes -> %d cards", len(records), len(scenes), len(kept))
    return kept


def thumb(path: Path, max_side: int = 900) -> str:
    image = cv2.imread(str(path))
    if image is None:
        return ""
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale < 1.0:
        image = cv2.resize(image, (int(width * scale), int(height * scale)))
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
    return base64.b64encode(buffer).decode("ascii") if ok else ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scan", type=Path, required=True, help="detect_cleavage_local output dir")
    parser.add_argument("--out", type=Path, help="where to write (default: <scan>/review)")
    parser.add_argument("--gallery", default="grouped_gallery.html")
    parser.add_argument("--per-scene", type=int, default=3, help="cards kept per scene")
    parser.add_argument("--gap", type=int, default=5, help="seconds of silence that ends a scene")
    parser.add_argument("--min-score", type=float, default=0.0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    records = [r for r in read_gallery(args.scan / args.gallery) if r["score"] >= args.min_score]
    if not records:
        logger.error("no matches found in %s", args.scan / args.gallery)
        return 1
    kept = thin(records, args.gap, args.per_scene)
    out_dir = args.out or (args.scan / "review")
    out_dir.mkdir(parents=True, exist_ok=True)

    items = []
    for record in kept:
        encoded = thumb(args.scan / record["image"])
        if not encoded:
            continue
        items.append({
            "id": f"t{record['seconds']:06d}",
            "src": f"data:image/jpeg;base64,{encoded}",
            **{k: record[k] for k in ("score", "prominence", "timestamp", "scene",
                                      "scene_size", "scene_span")},
        })
    items.sort(key=lambda i: -i["score"])
    page = out_dir / "review.html"
    page.write_text(_TEMPLATE.replace("__ITEMS__", json.dumps(items)), encoding="utf-8")
    print(f"\n{len(items)} cards -> {page}")
    print(f"  {len({i['scene'] for i in items})} scenes, score range "
          f"{min(i['score'] for i in items):.2f}-{max(i['score'] for i in items):.2f}")
    return 0


_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Scan review</title>
<style>
 body { font-family: system-ui, sans-serif; background:#121212; color:#eee; margin:0; padding:24px; }
 h1 { margin:0 0 4px; font-size:1.3rem; }
 .muted { color:#999; font-size:.85rem; }
 .bar { position:sticky; top:0; background:#1b1b1b; border:1px solid #333; border-radius:8px;
        padding:12px 16px; margin:16px 0; display:flex; gap:16px; align-items:center;
        flex-wrap:wrap; z-index:5; }
 button { background:#2a2a2a; color:#eee; border:1px solid #444; border-radius:6px;
          padding:7px 13px; cursor:pointer; font-size:.9rem; }
 button:hover { background:#383838; }
 button.primary { background:#1e6fd9; border-color:#1e6fd9; }
 .grid { display:flex; flex-wrap:wrap; gap:18px; }
 .card { background:#1e1e1e; border:2px solid #333; border-radius:8px; padding:10px; width:340px; }
 .card.yes { border-color:#00c853; }
 .card.no  { border-color:#7a2020; opacity:.5; }
 .card img { width:100%; border-radius:4px; display:block; }
 .row { display:flex; justify-content:space-between; margin-top:8px; font-size:.9rem; }
 .score { color:#ff9800; font-weight:600; }
 .verdict { margin-top:8px; display:flex; gap:6px; }
 .verdict button { flex:1; padding:6px; font-size:.85rem; }
 kbd { background:#333; border-radius:3px; padding:1px 5px; font-size:.8rem; }
</style>
</head>
<body>
<h1>Scan review</h1>
<p class="muted">Nothing is pre-selected &mdash; every card needs a verdict. Click a card then
use <kbd>1</kbd> yes / <kbd>2</kbd> no, or the buttons. Download when done.</p>
<div class="bar">
  <span id="tally" class="muted"></span>
  <button id="untouched">Jump to first unjudged</button>
  <button id="allNo">Mark all remaining No</button>
  <button id="save" class="primary">Download labels.json</button>
</div>
<div class="grid" id="grid"></div>
<script>
const ITEMS = __ITEMS__;
const labels = {};
let focused = null;

function render() {
  const grid = document.getElementById('grid');
  grid.innerHTML = '';
  ITEMS.forEach(it => {
    const card = document.createElement('div');
    card.className = 'card' + (labels[it.id] === 1 ? ' yes' : labels[it.id] === 0 ? ' no' : '');
    card.id = 'c_' + it.id;
    card.onclick = () => { focused = it.id; };
    card.innerHTML =
      '<img src="' + it.src + '" loading="lazy">' +
      '<div class="row"><span class="score">score ' + it.score.toFixed(3) + '</span>' +
      '<span class="muted">t=' + it.timestamp + '</span></div>' +
      '<div class="muted">area ' + it.prominence.toFixed(1) + '% &middot; scene ' +
      it.scene_span + ' (' + it.scene_size + ' frames)</div>';
    const verdict = document.createElement('div');
    verdict.className = 'verdict';
    [['Yes', 1], ['No', 0], ['Skip', -1]].forEach(([text, value]) => {
      const button = document.createElement('button');
      button.textContent = text;
      button.onclick = (e) => { e.stopPropagation(); labels[it.id] = value; render(); };
      verdict.appendChild(button);
    });
    card.appendChild(verdict);
    grid.appendChild(card);
  });
  const yes = Object.values(labels).filter(v => v === 1).length;
  const no = Object.values(labels).filter(v => v === 0).length;
  document.getElementById('tally').textContent =
    ITEMS.length + ' cards \\u00b7 ' + yes + ' yes \\u00b7 ' + no + ' no \\u00b7 ' +
    (ITEMS.length - Object.keys(labels).length) + ' unjudged';
}

document.addEventListener('keydown', e => {
  if (!focused) return;
  if (e.key === '1') { labels[focused] = 1; render(); }
  else if (e.key === '2') { labels[focused] = 0; render(); }
});
document.getElementById('untouched').onclick = () => {
  const next = ITEMS.find(i => !(i.id in labels));
  if (next) { focused = next.id; document.getElementById('c_' + next.id)
    .scrollIntoView({behavior:'smooth', block:'center'}); }
};
document.getElementById('allNo').onclick = () => {
  ITEMS.forEach(i => { if (!(i.id in labels)) labels[i.id] = 0; }); render();
};
document.getElementById('save').onclick = () => {
  const blob = new Blob([JSON.stringify(labels, null, 2)], {type: 'application/json'});
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = 'labels.json';
  link.click();
};
render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
