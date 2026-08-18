#!/usr/bin/env python3
"""Score already-extracted frames with a vision LLM and emit a review page.

This exists to answer two questions with one pass:

    1. Does the vision LLM rank frames better than the trained stage-3 head?
    2. Can its verdicts seed a labelled dataset cheaply enough to be worth it?

It never decodes video.  It runs over frames a scan already wrote to disk, so
re-scoring is minutes rather than the ~16 the full scan costs.  Output is a
manifest (durable, for training later), a prelabel file, and a self-contained
review page whose ``labels.json`` download is the same shape ``train_head.py``
already consumes -- the LLM pre-seeds it, you correct it, the corrections
train the fast head.

    python tools/llm_rescore.py --frames "<...>/local_eval" --out "<...>/llm_review"

Unlike ``LLMCleavageHead``, a failed call is recorded as null, not 0.0.  A
scoring error and a confident "no cleavage" must not look the same in data
that will later become training labels.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import cv2
import requests

logger = logging.getLogger("llm_rescore")

_LEAD = (
    "You are analysing a single video frame to judge whether visible female "
    "cleavage is present, and how prominent it is. "
    "Output ONLY a valid JSON object, no prose, with this exact schema: "
)
_METRICS = (
    '"prominence_metrics": {'
    '"visibility": "none"|"low"|"medium"|"high", '
    '"depth": "none"|"shallow"|"deep", '
    '"clothing_type": "unknown"|"closed"|"plunge"|"bikini"|"other", '
    '"shot_scale": "close-up"|"medium"|"wide"'
    "}}"
)

# Two scales, because v1 anchors hard on round numbers: over 470 crops it emitted
# only 0.2/0.3/0.5/0.7/0.8/0.9, piling eight frames onto an identical 0.8 and
# leaving the operating band with no internal ordering. An integer 0-100 asks the
# same question on a scale models discretise less aggressively. Recorded in the
# manifest so runs on different scales are never silently pooled.
PROMPTS = {
    1: _LEAD + '{"score": <float 0.0-1.0, your confidence that visible cleavage is present>, ' + _METRICS,
    2: _LEAD + '{"score": <integer 0-100, your confidence that visible cleavage is present. '
               'Use the full range; avoid round multiples of ten>, ' + _METRICS,
}
PROMPT_VERSION = 1
PROMPT = PROMPTS[1]          # kept for callers that import it directly


def response_schema(version: int) -> dict:
    """Grammar-constrained decoding, so malformed JSON becomes impossible.

    ``parse_reply`` still runs -- this is belt and braces, and the fallback
    path matters when a server ignores ``response_format``.
    """

    score = ({"type": "number", "minimum": 0, "maximum": 1} if version == 1
             else {"type": "integer", "minimum": 0, "maximum": 100})
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "cleavage_score",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "score": score,
                    "prominence_metrics": {
                        "type": "object",
                        "properties": {
                            "visibility": {"type": "string", "enum": ["none", "low", "medium", "high"]},
                            "depth": {"type": "string", "enum": ["none", "shallow", "deep"]},
                            "clothing_type": {"type": "string",
                                              "enum": ["unknown", "closed", "plunge", "bikini", "other"]},
                            "shot_scale": {"type": "string", "enum": ["close-up", "medium", "wide"]},
                        },
                        "required": ["visibility", "depth", "clothing_type", "shot_scale"],
                    },
                },
                "required": ["score", "prominence_metrics"],
            },
        },
    }


# -- talking to LM Studio ------------------------------------------------


def pick_model(endpoint: str, override: str | None) -> str:
    """Prefer an explicitly named model, else the first vision-capable one."""

    if override:
        return override
    base = endpoint.rsplit("/chat/completions", 1)[0]
    try:
        data = requests.get(f"{base}/models", timeout=10).json()
        ids = [m["id"] for m in data.get("data", [])]
    except Exception as exc:  # nothing loaded, or not LM Studio
        logger.warning("Could not list models (%s); falling back to 'local-model'.", exc)
        return "local-model"
    for identifier in ids:
        if "-vl" in identifier or "vision" in identifier or "llava" in identifier:
            logger.info("Auto-selected vision model %r (from %d loaded).", identifier, len(ids))
            return identifier
    logger.warning("No obviously vision-capable model among %s; using 'local-model'.", ids)
    return "local-model"


def encode(path: Path, max_side: int, min_side: int = 0) -> str:
    """Fit the image into the band the model can actually read.

    ROI crops come out as small as 128px.  Sent native they yield too few
    vision tokens to judge garment detail, so upscale them; downscale the
    large ones so a 1920x1080 frame does not blow up the request.
    """

    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"unreadable image: {path}")
    height, width = image.shape[:2]
    longest = max(height, width)
    scale = 1.0
    if longest > max_side:
        scale = max_side / longest
    elif min_side and longest < min_side:
        scale = min_side / longest
    if scale != 1.0:
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        image = cv2.resize(image, (int(width * scale), int(height * scale)),
                           interpolation=interpolation)
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError(f"could not encode: {path}")
    return base64.b64encode(buffer).decode("ascii")


def parse_reply(content: str, version: int = 1) -> tuple[float, dict]:
    """Small models fence their JSON and sometimes pad it with prose."""

    # A wedged KV cache makes the model emit one character forever ('?' x200,
    # finish_reason=length). That surfaced as a JSONDecodeError, which reads
    # like a fussy model rather than a server that needs reloading -- and it
    # affects every image at once, so it must be named, not silently retried.
    stripped = "".join(content.split())
    if len(stripped) > 40:
        char, count = max(((c, stripped.count(c)) for c in set(stripped)), key=lambda p: p[1])
        if count > 0.6 * len(stripped):
            raise ValueError(
                f"model degenerated: {count}/{len(stripped)} chars are {char!r}. "
                "Eject and reload the model in LM Studio -- its KV cache is wedged."
            )

    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).rsplit("```", 1)[0]
    text = text.strip()
    if not text.startswith("{"):
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise ValueError(f"no JSON object in reply: {content[:120]!r}")
        text = match.group(0)
    payload = json.loads(text)
    score = float(payload.get("score", 0.0))
    ceiling = 1.0 if version == 1 else 100.0
    if not 0.0 <= score <= ceiling:
        raise ValueError(f"score out of range for v{version}: {score}")
    # Normalise to [0,1] so downstream thresholds and AUCs stay comparable
    # across scales; the manifest records which scale produced it.
    return score / ceiling, payload.get("prominence_metrics") or {}


def score_one(path: Path, endpoint: str, model: str, max_side: int, retries: int,
              min_side: int = 0, version: int = 1, structured: bool = True) -> dict:
    b64 = encode(path, max_side, min_side)
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPTS[version]},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ],
        "temperature": 0.0,
        # Required, not optional. Without it LM Studio reserves the whole
        # remaining context window for output, so prompt + reservation exceeds
        # n_ctx as soon as the image is large and the call dies with a 400
        # "Context size has been exceeded". The reply is a small JSON object;
        # 200 tokens is ample.
        "max_tokens": 200,
    }
    if structured:
        payload["response_format"] = response_schema(version)
    last = ""
    for attempt in range(retries + 1):
        try:
            response = requests.post(endpoint, json=payload, timeout=180)
            response.raise_for_status()
            score, metrics = parse_reply(
                response.json()["choices"][0]["message"]["content"], version)
            return {"llm_score": score, "llm_metrics": metrics, "llm_error": None}
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
            logger.debug("attempt %d failed for %s: %s", attempt + 1, path.name, last)
            # LM Studio 0.4.20 dies on this model's grammar with "Unexpected
            # empty grammar stack". Drop the schema and keep the crop rather
            # than losing it -- parse_reply handles unconstrained output fine.
            grammar_failure = "grammar" in last or "response_format" in last
            if grammar_failure and payload.pop("response_format", None):
                logger.warning("server rejected response_format; continuing unstructured")
                continue
    logger.error("giving up on %s: %s", path.name, last)
    return {"llm_score": None, "llm_metrics": {}, "llm_error": last}


# -- recovering from a wedged runtime ------------------------------------

_RELOAD_LOCK = threading.Lock()
_LMS = Path.home() / ".lmstudio" / "bin" / "lms.exe"


def reload_model(model: str, context: int, timeout: int = 180) -> bool:
    """Unload and reload the model to clear a wedged KV cache.

    Certain crops put llama.cpp into a state where it emits one character
    forever, and it stays there for every subsequent request -- so a single
    bad image silently destroys the rest of a long run. Nothing client-side
    recovers it; the model has to be reloaded.
    """

    if not _LMS.exists():
        logger.error("lms CLI not found at %s -- cannot auto-recover", _LMS)
        return False
    try:
        subprocess.run([str(_LMS), "unload", "--all"], capture_output=True, timeout=timeout)
        done = subprocess.run(
            [str(_LMS), "load", model, "-c", str(context), "--parallel", "1", "-y"],
            capture_output=True, timeout=timeout)
        if done.returncode != 0:
            logger.error("model reload failed: %s", done.stderr.decode("utf-8", "replace")[:200])
            return False
        logger.info("  reloaded %s (context %d)", model, context)
        return True
    except Exception as exc:
        logger.error("model reload raised %s: %s", type(exc).__name__, exc)
        return False


def is_degenerate(result: dict) -> bool:
    return bool(result.get("llm_error") and "model degenerated" in result["llm_error"])


# -- pulling in what the scan already knew -------------------------------


def read_gallery(gallery: Path) -> dict[str, dict]:
    """Recover head score / prominence / timestamp from a generated gallery.

    Best-effort: the gallery is the only place this metadata currently lands
    on disk.  Missing metadata is not fatal -- the LLM pass stands alone.
    """

    if not gallery.exists():
        return {}
    html = gallery.read_text(encoding="utf-8", errors="replace")
    pattern = re.compile(
        r'data-prom="([0-9.]+)"[^>]*>\s*<img src="([^"]+)".*?Score: ([0-9.]+).*?Timestamp: ([0-9:]+)',
        re.S,
    )
    found = {}
    for prominence, src, score, timestamp in pattern.findall(html):
        found[Path(src).stem] = {
            "head_score": float(score),
            "geom_prominence": round(float(prominence), 3),
            "timestamp": timestamp,
        }
    logger.info("Recovered metadata for %d frames from %s", len(found), gallery.name)
    return found


# -- review page ---------------------------------------------------------


def write_review(out_dir: Path, records: list[dict], frames: Path, threshold: float) -> Path:
    items = []
    for record in records:
        image = frames / record["image"]
        if not image.exists():
            continue
        items.append(
            {
                **{k: record.get(k) for k in
                   ("id", "timestamp", "llm_score", "head_score", "geom_prominence", "llm_error")},
                "metrics": record.get("llm_metrics") or {},
                "src": "data:image/jpeg;base64,"
                       + base64.b64encode(encode_thumb(image)).decode("ascii"),
            }
        )
    items.sort(key=lambda item: -(item["llm_score"] if item["llm_score"] is not None else -1))
    html = (
        _REVIEW_TEMPLATE.replace("__ITEMS__", json.dumps(items))
        .replace("__THRESHOLD__", json.dumps(threshold))
    )
    path = out_dir / "llm_review.html"
    path.write_text(html, encoding="utf-8")
    return path


def encode_thumb(path: Path, max_side: int = 900) -> bytes:
    """Frames are 1920x1080; inlining them raw makes a page too heavy to open."""

    image = cv2.imread(str(path))
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale < 1.0:
        image = cv2.resize(image, (int(width * scale), int(height * scale)))
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
    return buffer.tobytes() if ok else b""


_REVIEW_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>LLM cleavage review</title>
<style>
 body { font-family: system-ui, sans-serif; background:#121212; color:#eee; margin:0; padding:24px; }
 h1 { margin:0 0 4px; font-size:1.3rem; }
 .muted { color:#999; font-size:.85rem; }
 .bar { position:sticky; top:0; background:#1b1b1b; border:1px solid #333; border-radius:8px;
        padding:12px 16px; margin:16px 0; display:flex; gap:18px; align-items:center; flex-wrap:wrap; z-index:5; }
 button { background:#2a2a2a; color:#eee; border:1px solid #444; border-radius:6px;
          padding:7px 13px; cursor:pointer; font-size:.9rem; }
 button:hover { background:#383838; }
 button.primary { background:#1e6fd9; border-color:#1e6fd9; }
 .grid { display:flex; flex-wrap:wrap; gap:18px; }
 .card { background:#1e1e1e; border:1px solid #333; border-radius:8px; padding:10px; width:330px; }
 .card.yes { border-color:#00c853; }
 .card.marginal { border-color:#c8a200; }
 .card.no  { border-color:#7a2020; opacity:.55; }
 .card img { width:100%; border-radius:4px; display:block; }
 .row { display:flex; justify-content:space-between; margin-top:8px; font-size:.9rem; }
 .llm { color:#00e676; font-weight:600; }
 .head { color:#ff9800; }
 .disagree { background:#3a2a00; border-color:#a06000; }
 .tags { color:#aaa; font-size:.8rem; margin-top:4px; }
 .err { color:#ff5252; font-size:.8rem; margin-top:4px; }
 .verdict { margin-top:8px; display:flex; gap:6px; }
 .verdict button { flex:1; padding:5px; font-size:.8rem; }
</style>
</head>
<body>
<h1>LLM cleavage review</h1>
<p class="muted">
<b>Yes</b> = clearly visible cleavage &middot;
<b>Marginal</b> = visible but minimal, the grey zone &middot;
<b>No</b> = not visible &middot;
<b>Skip</b> = genuinely cannot tell (blur, angle, motion).<br>
Marginal and Skip are both excluded from training, so neither forces you to guess &mdash;
but Marginal records <i>where</i> your boundary sits, which Skip does not.
Then download <code>labels.json</code>.</p>
<div class="bar">
  <span id="tally" class="muted"></span>
  <button id="onlyUnjudged">Show only unjudged</button>
  <button id="showAll">Show all</button>
  <button id="restNo">Mark all unjudged as No</button>
  <button id="save" class="primary">Download labels.json</button>
</div>
<div class="grid" id="grid"></div>
<script>
const ITEMS = __ITEMS__;
const THRESHOLD = __THRESHOLD__;
const labels = {};
// A threshold above 1.0 means "audit mode": pre-seed NOTHING. Seeding every
// card to 0 would silently export untouched cards as training negatives, which
// is worse than seeding them Yes -- it looks like review and isn't.
if (THRESHOLD <= 1.0) {
  ITEMS.forEach(it => { if (it.llm_score !== null) labels[it.id] = it.llm_score >= THRESHOLD ? 1 : 0; });
}

function disagrees(it) {
  if (it.llm_score === null || it.head_score === null || it.head_score === undefined) return false;
  return Math.abs(it.llm_score - it.head_score) >= 0.35;
}

function render(filter) {
  const grid = document.getElementById('grid');
  grid.innerHTML = '';
  ITEMS.filter(it => filter === 'unjudged' ? !(it.id in labels) : true).forEach(it => {
    const card = document.createElement('div');
    const v = labels[it.id];
    card.className = 'card' + (v === 1 ? ' yes' : v === 2 ? ' marginal' : v === 0 ? ' no' : '');
    const m = it.metrics || {};
    const head = (it.head_score === null || it.head_score === undefined)
                 ? '&mdash;' : it.head_score.toFixed(3);
    card.innerHTML =
      '<img src="' + it.src + '" loading="lazy">' +
      '<div class="row"><span class="llm">' +
        (it.llm_score === null ? '&mdash;' : 'LLM ' + it.llm_score.toFixed(3)) +
      '</span><span class="head">head ' + head + '</span></div>' +
      '<div class="tags">vis: ' + (m.visibility || '?') + ' &middot; depth: ' + (m.depth || '?') +
        ' &middot; ' + (m.clothing_type || '?') + ' &middot; ' + (m.shot_scale || '?') + '</div>' +
      '<div class="tags">t=' + (it.timestamp || '?') +
        ' &middot; area ' + (it.geom_prominence === null || it.geom_prominence === undefined
                             ? '?' : it.geom_prominence.toFixed(1) + '%') + '</div>' +
      (it.llm_error ? '<div class="err">' + it.llm_error + '</div>' : '');
    const verdict = document.createElement('div');
    verdict.className = 'verdict';
    [['Yes', 1], ['Marginal', 2], ['No', 0], ['Skip', -1]].forEach(([text, value]) => {
      const button = document.createElement('button');
      button.textContent = text;
      button.onclick = () => { labels[it.id] = value; render(filter); };
      verdict.appendChild(button);
    });
    card.appendChild(verdict);
    grid.appendChild(card);
  });
  const yes = Object.values(labels).filter(v => v === 1).length;
  const no = Object.values(labels).filter(v => v === 0).length;
  document.getElementById('tally').textContent =
    ITEMS.length + ' frames \\u00b7 ' + yes + ' yes \\u00b7 ' + no + ' no \\u00b7 ' +
    ITEMS.filter(disagrees).length + ' disagreements';
}

document.getElementById('onlyUnjudged').onclick = () => render('unjudged');
document.getElementById('showAll').onclick = () => render('all');
document.getElementById('restNo').onclick = () => {
  const n = ITEMS.filter(i => !(i.id in labels)).length;
  if (n && confirm('Mark ' + n + ' unjudged cards as No?')) {
    ITEMS.forEach(i => { if (!(i.id in labels)) labels[i.id] = 0; });
    render('all');
  }
};
document.getElementById('save').onclick = () => {
  const blob = new Blob([JSON.stringify(labels, null, 2)], {type: 'application/json'});
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = 'labels.json';
  link.click();
};
render('all');
</script>
</body>
</html>
"""


# -- metrics -------------------------------------------------------------


def auc(positives: list[float], negatives: list[float]) -> float | None:
    if not positives or not negatives:
        return None
    wins = 0.0
    for p in positives:
        for n in negatives:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(positives) * len(negatives))


def report(records: list[dict], truth: dict[str, int]) -> None:
    """Compare LLM against head on whatever subset has ground truth."""

    rows = [r for r in records if truth.get(r["id"]) in (0, 1) and r["llm_score"] is not None]
    if not rows:
        logger.info("No ground-truth overlap; skipping comparison.")
        return
    pos = [r for r in rows if truth[r["id"]] == 1]
    neg = [r for r in rows if truth[r["id"]] == 0]
    print(f"\nGround truth: {len(pos)} real, {len(neg)} false, over {len(rows)} scored frames.")
    for name, key in (("LLM score ", "llm_score"), ("head score", "head_score"),
                      ("area prom ", "geom_prominence")):
        p = [r[key] for r in pos if r.get(key) is not None]
        n = [r[key] for r in neg if r.get(key) is not None]
        value = auc(p, n)
        if value is None:
            continue
        print(f"  AUC {name} = {value:.3f}" + ("   <- coin flip is 0.500" if key == "llm_score" else ""))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=Path, required=True, help="directory of extracted frames")
    parser.add_argument("--out", type=Path, help="output directory (default: <frames>/llm)")
    parser.add_argument("--glob", default="match_*.jpg", help="frame filename pattern")
    parser.add_argument("--gallery", type=Path,
                        help="gallery HTML to recover head scores from "
                             "(default: <frames>/grouped_gallery.html)")
    parser.add_argument("--endpoint", default="http://localhost:1234/v1/chat/completions")
    parser.add_argument("--model", help="model id (default: auto-detect a vision model)")
    parser.add_argument("--max-side", type=int, default=1024, help="downscale before sending")
    parser.add_argument("--scale-100", action="store_true",
                        help="ask for an integer 0-100 instead of a float 0.0-1.0 (prompt v2)")
    parser.add_argument("--no-recover", action="store_true",
                        help="do not auto-reload the model when a crop wedges it")
    parser.add_argument("--reload-context", type=int, default=8192,
                        help="context length to reload with after a wedge")
    parser.add_argument("--structured", action="store_true",
                        help="send a json_schema response_format. OFF by default: LM Studio "
                             "0.4.20 dies with 'Unexpected empty grammar stack' on this model, "
                             "and json_object mode is not supported at all. parse_reply already "
                             "handles fenced and prose-padded JSON, so this buys little today.")
    parser.add_argument("--min-side", type=int, default=0,
                        help="upscale small crops to at least this long edge (try 512 for ROIs)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--prelabel-threshold", type=float, default=0.5,
                        help="LLM score at or above which the review page pre-seeds 'yes'")
    parser.add_argument("--truth", type=Path, help="labels.json to score the LLM against")
    parser.add_argument("--input-mode", default="full-frame", choices=("full-frame", "roi-crop"),
                        help="recorded in the manifest; the two are not comparable")
    parser.add_argument("--video", default="", help="source video name recorded in the manifest")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(message)s")

    version = 2 if args.scale_100 else 1
    images = sorted(args.frames.glob(args.glob))
    if not images:
        logger.error("No frames matching %s in %s", args.glob, args.frames)
        return 1
    out_dir = args.out or (args.frames / "llm")
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata = read_gallery(args.gallery or (args.frames / "grouped_gallery.html"))
    model = pick_model(args.endpoint, args.model)
    logger.info("Scoring %d frames with %r ...", len(images), model)

    def work(path: Path) -> dict:
        result = score_one(path, args.endpoint, model, args.max_side, args.retries,
                           args.min_side, version, args.structured)
        # One poison crop wedges the runtime for every request that follows, so
        # recovery has to happen immediately or the rest of the run is lost.
        # Reload, retry once; if it wedges again the crop itself is the cause --
        # quarantine it and reload so the queue behind it still completes.
        if is_degenerate(result) and not args.no_recover:
            with _RELOAD_LOCK:
                logger.warning("%s wedged the model; reloading", path.name)
                if reload_model(model, args.reload_context):
                    result = score_one(path, args.endpoint, model, args.max_side, 0,
                                       args.min_side, version, args.structured)
                    if is_degenerate(result):
                        logger.error("  %s is a poison crop -- quarantined", path.name)
                        result = {"llm_score": None, "llm_metrics": {},
                                  "llm_error": "poison crop: wedges the model runtime"}
                        reload_model(model, args.reload_context)
        note = "FAILED" if result["llm_score"] is None else f"{result['llm_score']:.3f}"
        logger.info("  %-18s llm=%s", path.name, note)
        return {
            "id": path.stem,
            "image": path.name,
            "video": args.video or args.frames.parent.name,
            **metadata.get(path.stem, {"head_score": None, "geom_prominence": None, "timestamp": None}),
            **result,
        }

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        records = list(pool.map(work, images))

    failures = sum(1 for r in records if r["llm_score"] is None)
    manifest = {
        "schema": "person-video-extractor.llm-scores",
        "schema_version": 1,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "endpoint": args.endpoint,
        "prompt_version": version,
        "score_scale": "float-0-1" if version == 1 else "int-0-100 (normalised)",
        "structured_output": args.structured,
        "input_mode": args.input_mode,
        "frames_dir": str(args.frames.resolve()),
        "records": records,
    }
    (out_dir / "llm_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    prelabels = {r["id"]: int(r["llm_score"] >= args.prelabel_threshold)
                 for r in records if r["llm_score"] is not None}
    (out_dir / "llm_prelabels.json").write_text(json.dumps(prelabels, indent=2), encoding="utf-8")
    page = write_review(out_dir, records, args.frames, args.prelabel_threshold)

    print(f"\nScored {len(records)} frames ({failures} failed).")
    print(f"  manifest : {out_dir / 'llm_manifest.json'}")
    print(f"  review   : {page}")
    if args.truth and args.truth.exists():
        report(records, json.loads(args.truth.read_text(encoding="utf-8")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
