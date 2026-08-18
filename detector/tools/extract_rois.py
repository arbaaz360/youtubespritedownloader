#!/usr/bin/env python3
"""Regenerate the ROI crops the stage-3 head scored, from saved full frames.

A scan writes full frames to disk but not the crop it actually judged, which
makes the two impossible to compare after the fact.  This replays stage 1 and
the ROI geometry over saved frames -- no video decode, no Docker -- so a crop
can be handed to a different scorer and compared like for like.

Only the top proposal per frame is written, under the frame's own stem, so
crop ids stay joinable with per-frame labels.

    python tools/extract_rois.py --frames "<...>/local_eval" --out "<...>/rois"
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from person_extractor.cleavage import CleavageConfig, build_proposals, crop_roi
from person_extractor.proposals import NudeNetOnnx, resolve_model

logger = logging.getLogger("extract_rois")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--glob", default="match_*.jpg")
    parser.add_argument("--proposal-model", default="640m")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pad", type=float, default=0.0,
                        help="extra context around the ROI as a fraction of its size; "
                             "0.0 reproduces exactly what the head sees")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    images = sorted(args.frames.glob(args.glob))
    if not images:
        logger.error("No frames matching %s in %s", args.glob, args.frames)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)

    model_path, target = resolve_model(args.proposal_model)
    logger.info("Stage 1: %s at %d", Path(model_path).name, target)
    detector = NudeNetOnnx(model_path, target_size=target, device=args.device)
    config = CleavageConfig()

    manifest = []
    misses = 0
    for path in images:
        frame = cv2.imread(str(path))
        if frame is None:
            logger.warning("unreadable: %s", path.name)
            continue
        shape = (frame.shape[0], frame.shape[1])
        proposals = build_proposals(list(detector.detect(frame)), shape, config)
        if not proposals:
            misses += 1
            logger.warning("no proposal for %s -- stage 1 found nothing", path.name)
            manifest.append({"id": path.stem, "crop": None, "proposals": 0})
            continue

        best = proposals[0]
        roi = best.roi
        if args.pad > 0:
            box = roi.as_tuple()
            x1, y1, x2, y2 = box
            dx, dy = (x2 - x1) * args.pad, (y2 - y1) * args.pad
            roi = type(roi)(max(0, x1 - dx), max(0, y1 - dy),
                            min(shape[1], x2 + dx), min(shape[0], y2 + dy))
        crop = crop_roi(frame, roi)
        if crop.size == 0:
            misses += 1
            logger.warning("empty crop for %s", path.name)
            manifest.append({"id": path.stem, "crop": None, "proposals": len(proposals)})
            continue

        out_path = args.out / f"{path.stem}.jpg"
        cv2.imwrite(str(out_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        height, width = crop.shape[:2]
        manifest.append({
            "id": path.stem,
            "crop": out_path.name,
            "proposals": len(proposals),
            "roi": [round(float(v), 2) for v in roi.as_tuple()],
            "crop_size": [width, height],
            "frame_size": [shape[1], shape[0]],
        })
        logger.info("  %-18s -> %4dx%-4d  (%d proposals)", path.name, width, height, len(proposals))

    (args.out / "roi_manifest.json").write_text(
        json.dumps({"pad": args.pad, "proposal_model": args.proposal_model,
                    "records": manifest}, indent=2), encoding="utf-8")
    print(f"\nWrote {len(manifest) - misses} crops to {args.out} ({misses} without a usable ROI).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
