#!/usr/bin/env python3
"""Measure where candidate frames die in the cascade.

A scan reports only what survived, which makes a recall problem invisible: a
frame rejected at stage 1 and a frame rejected by the threshold look identical
from the output side (absent).  This samples a video evenly, runs stage 1 and
stage 3 with dedupe off, and reports the whole distribution -- including the
frames that failed -- so the losing gate can be named.

Every frame that produced a proposal gets its crop written, whatever it scored.
Those crops are the input to ``tools/llm_rescore.py``: scoring the *rejected*
ones is how you find out what the threshold is throwing away.

    python tools/funnel_probe.py --video "<...>.mp4" --out "<...>/funnel" --step 15
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from person_extractor.cleavage import CleavageConfig, CleavageDetector, CleavageHead, ClipEmbedder
from person_extractor.proposals import NudeNetOnnx, resolve_model

logger = logging.getLogger("funnel_probe")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--step", type=float, default=15.0, help="seconds between sampled frames")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, default=0.0, help="0 = end of video")
    parser.add_argument("--threshold", type=float, default=0.55, help="the gate being audited")
    parser.add_argument("--head", default="models/cleavage_head.json")
    parser.add_argument("--proposal-model", default="640m")
    parser.add_argument("--proposal-score", type=float, default=0.10,
                        help="stage-1 confidence floor, as detect_cleavage_local.py sets it")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--save-all-crops", action="store_true", default=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    crops_dir = args.out / "crops"
    crops_dir.mkdir(exist_ok=True)

    capture = cv2.VideoCapture(str(args.video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    total = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    duration = total / fps
    end = args.end or duration
    stamps = np.arange(args.start, end, args.step)
    logger.info("%.1f min video; sampling %d frames every %.1fs", duration / 60, len(stamps), args.step)

    model_path, target = resolve_model(args.proposal_model)
    detector = CleavageDetector(
        # dedupe off: sampled frames are seconds apart, nothing is a near-duplicate,
        # and leaving it on would silently drop frames this probe exists to count.
        CleavageConfig(device=args.device, head_path=args.head,
                       proposal_model=args.proposal_model, dedupe_enabled=False),
        NudeNetOnnx(model_path, target, args.device, score_threshold=args.proposal_score),
        ClipEmbedder(None, args.device),
        CleavageHead.load(args.head),
    )

    records: list[dict] = []
    batch: list[np.ndarray] = []
    meta: list[float] = []

    def flush() -> None:
        if not batch:
            return
        for frame, seconds, result in zip(batch, meta, detector.score_frames(batch)):
            entry = {
                "id": f"t{int(seconds):06d}",
                "seconds": round(float(seconds), 2),
                "timestamp": f"{int(seconds)//60:02d}:{int(seconds)%60:02d}",
                "proposals": result.proposal_count,
                "head_score": round(float(result.score), 4),
                "passed": bool(result.score >= args.threshold),
                "crop": None,
            }
            if result.proposal_count and result.roi:
                x0, y0, x1, y1 = (int(v) for v in result.roi)
                x0, y0 = max(0, x0), max(0, y0)
                crop = frame[y0:y1, x0:x1]
                if crop.size:
                    name = f"{entry['id']}.jpg"
                    cv2.imwrite(str(crops_dir / name), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    entry["crop"] = name
                    entry["crop_size"] = [crop.shape[1], crop.shape[0]]
            records.append(entry)
        batch.clear()
        meta.clear()

    for index, seconds in enumerate(stamps):
        capture.set(cv2.CAP_PROP_POS_MSEC, float(seconds) * 1000.0)
        ok, frame = capture.read()
        if not ok:
            continue
        batch.append(frame)
        meta.append(float(seconds))
        if len(batch) >= args.batch:
            flush()
            if index % (args.batch * 10) < args.batch:
                logger.info("  %d/%d sampled (%.0f%%)", index, len(stamps), 100 * index / len(stamps))
    flush()
    capture.release()

    sampled = len(records)
    no_proposal = sum(1 for r in records if not r["proposals"])
    with_proposal = sampled - no_proposal
    passed = sum(1 for r in records if r["passed"])
    (args.out / "funnel.json").write_text(
        json.dumps({"video": str(args.video), "step": args.step, "threshold": args.threshold,
                    "records": records}, indent=2), encoding="utf-8")

    print(f"\n{'':-<58}\nFUNNEL over {sampled} sampled frames ({args.step}s apart)\n{'':-<58}")
    print(f"  stage 1: no proposal at all   {no_proposal:6d}  ({100*no_proposal/sampled:5.1f}%)")
    print(f"  stage 1: >=1 proposal         {with_proposal:6d}  ({100*with_proposal/sampled:5.1f}%)")
    print(f"  stage 3: score >= {args.threshold:.2f}       {passed:6d}  ({100*passed/sampled:5.1f}% of all,"
          f" {100*passed/max(1,with_proposal):5.1f}% of proposed)")
    scored = sorted(r["head_score"] for r in records if r["proposals"])
    if scored:
        print("\n  head-score distribution among frames WITH a proposal:")
        for low in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9):
            high = {0.0: 0.1, 0.1: 0.2, 0.2: 0.3, 0.3: 0.4, 0.4: 0.5,
                    0.5: 0.55, 0.55: 0.6, 0.6: 0.7, 0.7: 0.8, 0.8: 0.9, 0.9: 1.01}[low]
            count = sum(1 for s in scored if low <= s < high)
            bar = "#" * int(60 * count / max(1, len(scored)))
            mark = "  <- cutoff" if low == 0.5 else ""
            print(f"    {low:4.2f}-{high:4.2f}  {count:5d}  {bar}{mark}")
    near = [r for r in records if r["proposals"] and 0.35 <= r["head_score"] < args.threshold]
    print(f"\n  {len(near)} frames scored 0.35-{args.threshold:.2f} -- rejected, but only just.")
    print(f"  Crops written to {crops_dir} ({sum(1 for r in records if r['crop'])} total).")
    print(f"  Next: tools/llm_rescore.py --frames \"{crops_dir}\" --glob '*.jpg' --min-side 512")
    return 0


if __name__ == "__main__":
    sys.exit(main())
