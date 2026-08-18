#!/usr/bin/env python3
"""Fit the stage-3 classifier on labelled crops and report honest metrics.

    python tools/train_head.py --dataset dataset --labels labels.json \
        --out models/cleavage_head.json

Design notes
------------
The head is an L2-regularised logistic regression over [CLIP embedding |
cheap appearance features].  With a few hundred labels that is the right
capacity: enough to carve a decision boundary in a space where clothing styles
are already well separated, far too little to overfit a frozen 512-d encoder
the way a fine-tuned network would.

All reported numbers come from *grouped* cross-validation, splitting by source
video.  Random splits would put near-identical frames from the same shot on
both sides and report a score that collapses the moment you scan a new video.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger("train_head")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True, help="directory written by mine_crops.py")
    parser.add_argument("--labels", type=Path, required=True, help="labels.json from the labeller")
    parser.add_argument("--out", type=Path, default=Path("models/cleavage_head.json"))
    parser.add_argument("--C", type=float, default=1.0, help="inverse regularisation strength")
    parser.add_argument(
        "--target-precision",
        type=float,
        default=0.90,
        help="threshold is chosen as the highest-recall point meeting this precision",
    )
    parser.add_argument(
        "--no-embed",
        action="store_true",
        help="train on the cheap features only (much weaker; useful as a baseline)",
    )
    return parser.parse_args(argv)


def load_dataset(dataset: Path, labels_path: Path, use_embeddings: bool):
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    records = {r["id"]: r for r in manifest["records"]}

    embeddings = {}
    if use_embeddings:
        archive = dataset / "embeddings.npz"
        if not archive.exists():
            raise SystemExit(
                f"{archive} is missing. Re-run mine_crops.py without --no-embed, "
                "or train with --no-embed."
            )
        data = np.load(archive, allow_pickle=False)
        embeddings = dict(zip(data["ids"].tolist(), data["embeddings"]))

    features, targets, groups, ids = [], [], [], []
    skipped = 0
    for identifier, label in labels.items():
        if label not in (0, 1):
            skipped += 1
            continue
        record = records.get(identifier)
        if record is None:
            skipped += 1
            continue
        vector = np.asarray(record["features"], dtype=np.float32)
        if use_embeddings:
            embedding = embeddings.get(identifier)
            if embedding is None:
                skipped += 1
                continue
            vector = np.concatenate([np.asarray(embedding, dtype=np.float32), vector])
        features.append(vector)
        targets.append(int(label))
        groups.append(record["video"])
        ids.append(identifier)

    if not features:
        raise SystemExit("No usable labelled crops found.")
    logger.info("Loaded %d labelled crops (%d skipped).", len(features), skipped)
    return (
        np.stack(features),
        np.asarray(targets, dtype=np.int32),
        np.asarray(groups),
        ids,
        manifest["handcrafted_features"],
    )


def threshold_for_precision(labels, scores, target: float):
    """Highest-recall threshold whose precision reaches ``target``."""

    order = np.argsort(-scores)
    sorted_labels = labels[order]
    sorted_scores = scores[order]
    true_positives = np.cumsum(sorted_labels)
    predicted = np.arange(1, len(labels) + 1)
    precision = true_positives / predicted
    recall = true_positives / max(1, labels.sum())

    best = None
    for index in range(len(labels)):
        if precision[index] >= target:
            best = (float(sorted_scores[index]), float(precision[index]), float(recall[index]))
    if best is None:
        index = int(np.argmax(precision))
        logger.warning(
            "No threshold reaches precision %.2f; falling back to the best available (%.3f).",
            target,
            precision[index],
        )
        best = (float(sorted_scores[index]), float(precision[index]), float(recall[index]))
    return best


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import LeaveOneGroupOut
    from sklearn.preprocessing import StandardScaler

    use_embeddings = not args.no_embed
    X, y, groups, ids, feature_names = load_dataset(args.dataset, args.labels, use_embeddings)

    positives = int(y.sum())
    logger.info("Positives: %d | negatives: %d", positives, len(y) - positives)
    if positives < 20 or len(y) - positives < 20:
        logger.warning(
            "Fewer than 20 examples on one side. Metrics below will be unstable; "
            "label more crops before trusting them."
        )

    unique_groups = np.unique(groups)
    out_of_fold = np.full(len(y), np.nan, dtype=np.float64)
    if len(unique_groups) >= 2:
        splitter = LeaveOneGroupOut()
        for train_index, test_index in splitter.split(X, y, groups):
            if len(np.unique(y[train_index])) < 2:
                continue
            scaler = StandardScaler().fit(X[train_index])
            model = LogisticRegression(C=args.C, max_iter=4000, class_weight="balanced")
            model.fit(scaler.transform(X[train_index]), y[train_index])
            out_of_fold[test_index] = model.predict_proba(scaler.transform(X[test_index]))[:, 1]
        evaluated = ~np.isnan(out_of_fold)
        logger.info(
            "Leave-one-video-out evaluation over %d videos, %d crops.",
            len(unique_groups),
            int(evaluated.sum()),
        )
    else:
        logger.warning(
            "Only one source video. Cross-validation cannot estimate generalisation; "
            "mine crops from at least two or three different videos."
        )
        evaluated = np.zeros(len(y), dtype=bool)

    report: dict = {}
    if evaluated.any():
        from sklearn.metrics import average_precision_score, roc_auc_score

        eval_y = y[evaluated]
        eval_scores = out_of_fold[evaluated]
        report["average_precision"] = float(average_precision_score(eval_y, eval_scores))
        if len(np.unique(eval_y)) > 1:
            report["roc_auc"] = float(roc_auc_score(eval_y, eval_scores))
        threshold, precision, recall = threshold_for_precision(
            eval_y, eval_scores, args.target_precision
        )
        report.update(
            {
                "suggested_threshold": round(threshold, 4),
                "precision_at_threshold": round(precision, 4),
                "recall_at_threshold": round(recall, 4),
            }
        )
        logger.info("Out-of-fold average precision: %.3f", report["average_precision"])
        logger.info(
            "Suggested --cleavage-threshold %.3f  (precision %.3f, recall %.3f)",
            threshold,
            precision,
            recall,
        )
        logger.info("Operating points:")
        for candidate in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            predicted = eval_scores >= candidate
            if predicted.sum() == 0:
                continue
            candidate_precision = float(eval_y[predicted].sum() / predicted.sum())
            candidate_recall = float(eval_y[predicted].sum() / max(1, eval_y.sum()))
            logger.info(
                "  threshold %.2f -> precision %.3f, recall %.3f (%d flagged)",
                candidate,
                candidate_precision,
                candidate_recall,
                int(predicted.sum()),
            )
    else:
        report["suggested_threshold"] = 0.5

    # Final model trained on everything.
    scaler = StandardScaler().fit(X)
    model = LogisticRegression(C=args.C, max_iter=4000, class_weight="balanced")
    model.fit(scaler.transform(X), y)

    payload = {
        "schema": "person-video-extractor.cleavage-head",
        "schema_version": 1,
        "head_id": dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "uses_embedding": bool(use_embeddings),
        "handcrafted_features": list(feature_names),
        "mean": scaler.mean_.astype(float).tolist(),
        "scale": scaler.scale_.astype(float).tolist(),
        "coef": model.coef_.astype(float).ravel().tolist(),
        "intercept": float(model.intercept_[0]),
        "training": {
            "crops": int(len(y)),
            "positives": positives,
            "videos": sorted(str(g) for g in unique_groups),
            "C": args.C,
        },
        "evaluation": report,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    logger.info("Wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
