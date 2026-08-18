#!/usr/bin/env python3
"""Turn reviewed harvest labels into a dataset ``train_head.py`` can fit.

``funnel_probe.py`` writes crops but not the features behind them, and the
features cannot be recovered from a crop alone -- ``handcrafted_features``
needs the whole ``Proposal`` (covered/exposed scores, the face box, whether
the ROI was face-anchored) plus the source frame's dimensions.  So this
re-derives everything from the video at each labelled timestamp.

Re-deriving rather than caching is deliberate: features computed here are
produced by the same code path inference uses, so a change to the ROI geometry
cannot silently desynchronise the training set from the scorer.

It reproduces ``funnel_probe``'s crop choice exactly -- the proposal the *head*
scored highest, not ``proposals[0]`` -- because that is the crop that was put
in front of the reviewer.  Picking a different proposal would attach a human
verdict to an image the human never saw.

    python tools/build_dataset.py --harvest <dir> --labels labels.json --out dataset
    python tools/build_dataset.py --harvest <dir2> --labels labels2.json --out dataset --append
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

from person_extractor.cleavage import (
    HANDCRAFTED_FEATURE_NAMES,
    CleavageConfig,
    CleavageHead,
    ClipEmbedder,
    build_proposals,
    crop_roi,
    handcrafted_features,
)
from person_extractor.proposals import NudeNetOnnx, resolve_model

logger = logging.getLogger("build_dataset")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--harvest", type=Path, required=True,
                        help="funnel_probe output dir (must contain funnel.json)")
    parser.add_argument("--labels", type=Path, required=True, help="reviewed labels.json")
    parser.add_argument("--out", type=Path, required=True, help="dataset directory to write")
    parser.add_argument("--append", action="store_true",
                        help="merge into an existing dataset instead of replacing it")
    parser.add_argument("--video", type=Path, help="override the path recorded in funnel.json")
    parser.add_argument("--name", help="group name for leave-one-video-out (default: harvest dir)")
    parser.add_argument("--head", default="models/cleavage_head.json",
                        help="only used to pick the same proposal the reviewer saw")
    parser.add_argument("--proposal-model", default="640m")
    parser.add_argument("--proposal-score", type=float, default=0.10)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    funnel = json.loads((args.harvest / "funnel.json").read_text(encoding="utf-8"))
    video = args.video or Path(funnel["video"])
    if not video.exists():
        logger.error("source video not found: %s", video)
        return 1
    group = args.name or args.harvest.name
    # Keep tier 2 ("marginal": technically visible, not wanted in output). It is
    # recorded rather than folded into either class, so the yes/no/marginal
    # mapping stays a decision made at training time and can be re-tested.
    labels = {k: v for k, v in json.loads(args.labels.read_text(encoding="utf-8")).items()
              if v in (0, 1, 2)}
    by_id = {r["id"]: r for r in funnel["records"]}
    wanted = [(i, by_id[i]) for i in labels if i in by_id and by_id[i].get("crop")]
    wanted.sort(key=lambda pair: pair[1]["seconds"])
    logger.info("%s: %d labelled crops to rebuild (%d yes, %d marginal)",
                group, len(wanted), sum(1 for i, _ in wanted if labels[i] == 1),
                sum(1 for i, _ in wanted if labels[i] == 2))
    if not wanted:
        logger.error("no labelled ids overlap this harvest")
        return 1

    model_path, target = resolve_model(args.proposal_model)
    detector = NudeNetOnnx(model_path, target, args.device, score_threshold=args.proposal_score)
    embedder = ClipEmbedder(None, args.device)
    head = CleavageHead.load(args.head)
    config = CleavageConfig(device=args.device, head_path=args.head, dedupe_enabled=False)

    crops_dir = args.out / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video))

    records: list[dict] = []
    vectors: dict[str, np.ndarray] = {}
    misses = 0
    for index, (identifier, entry) in enumerate(wanted):
        capture.set(cv2.CAP_PROP_POS_MSEC, float(entry["seconds"]) * 1000.0)
        ok, frame = capture.read()
        if not ok:
            misses += 1
            continue
        shape = (frame.shape[0], frame.shape[1])
        proposals = build_proposals(list(detector.detect(frame)), shape, config)
        crops = [crop_roi(frame, p.roi) for p in proposals]
        keep = [(p, c) for p, c in zip(proposals, crops) if c.size]
        if not keep:
            misses += 1
            logger.warning("%s: no usable proposal on re-read", identifier)
            continue
        proposals, crops = [p for p, _ in keep], [c for _, c in keep]
        feats = np.stack([handcrafted_features(c, p, shape) for c, p in zip(crops, proposals)])
        embeds = embedder.embed(crops, 16)
        # Same selection rule as funnel_probe: whichever proposal the head ranked
        # top is the crop the reviewer actually judged.
        best = int(np.argmax(head.score(embeds, feats)))

        # Crop ids are timestamps, unique within a video but NOT across them --
        # every video has a t000030. Namespacing by group is what stops an
        # append from overwriting an earlier video's crops and records.
        uid = f"{group}__{identifier}"
        cv2.imwrite(str(crops_dir / f"{uid}.jpg"), crops[best],
                    [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        records.append({
            "id": uid,
            "source_id": identifier,
            "video": group,
            "timestamp": entry["seconds"],
            "features": [float(v) for v in feats[best]],
            "face_anchored": bool(proposals[best].face_anchored),
            "source": str(video),
        })
        vectors[uid] = np.asarray(embeds[best], dtype=np.float32)
        if index % 25 == 0:
            logger.info("  %d/%d rebuilt", index, len(wanted))
    capture.release()

    manifest_path = args.out / "manifest.json"
    label_path = args.out / "labels.json"
    merged_labels: dict[str, int] = {}
    if args.append and manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        known = {r["id"] for r in records}
        kept = [r for r in existing["records"] if r["id"] not in known]
        records = kept + records
        archive = args.out / "embeddings.npz"
        if archive.exists():
            old = np.load(archive, allow_pickle=False)
            for key, vector in zip(old["ids"].tolist(), old["embeddings"]):
                vectors.setdefault(key, vector)
        if label_path.exists():
            merged_labels.update(json.loads(label_path.read_text(encoding="utf-8")))
        logger.info("appended to existing dataset (%d prior records kept)", len(kept))

    merged_labels.update({r["id"]: labels[r["source_id"]]
                          for r in records
                          if r.get("source_id") in labels and r["video"] == group})
    manifest_path.write_text(json.dumps({
        "schema": "person-video-extractor.crop-manifest",
        "schema_version": 1,
        "handcrafted_features": list(HANDCRAFTED_FEATURE_NAMES),
        "records": records,
    }, indent=1), encoding="utf-8")
    label_path.write_text(json.dumps(merged_labels, indent=1), encoding="utf-8")
    ids = [r["id"] for r in records if r["id"] in vectors]
    np.savez_compressed(args.out / "embeddings.npz",
                        ids=np.asarray(ids),
                        embeddings=np.stack([vectors[i] for i in ids]))

    groups: dict[str, list[int]] = {}
    for record in records:
        groups.setdefault(record["video"], []).append(merged_labels.get(record["id"], 0))
    print(f"\nDataset at {args.out} ({misses} frames unreadable)")
    print(f"{'group':<20}{'crops':>8}{'positive':>10}")
    for name, values in sorted(groups.items()):
        print(f"  {name:<18}{len(values):>8}{sum(values):>10}")
    total = sum(len(v) for v in groups.values())
    positives = sum(sum(v) for v in groups.values())
    print(f"  {'TOTAL':<18}{total:>8}{positives:>10}")
    if positives < 200:
        print(f"\n  {positives} positives is still thin -- the head has 525 features. "
              "Harvest more before trusting any metric it reports.")
    print(f"\nNext: python tools/train_head.py --dataset {args.out} "
          f"--labels {label_path} --out models/cleavage_head_v2.json --C 0.1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
