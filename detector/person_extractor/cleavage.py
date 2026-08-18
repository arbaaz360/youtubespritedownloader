"""Two-stage visible-cleavage detection.

Why this module exists
----------------------
The previous implementation asked NudeNet a question it cannot answer.
``FEMALE_BREAST_EXPOSED`` means *bare* breast (areola/nipple visible).  Visible
cleavage in clothed footage is, by definition, *not* that class -- NudeNet files
it under ``FEMALE_BREAST_COVERED``, the same class it assigns to a turtleneck.
Thresholding ``FEMALE_BREAST_EXPOSED`` at 0.20 therefore samples the model's
noise floor: it misses real cleavage and fires on unrelated skin-toned texture.

The fix is a cascade that uses NudeNet only for what it is reliable at --
localising a female chest -- and delegates the actual visual judgement to a
second stage operating on a scale-normalised crop:

    stage 0   decode a sampled frame (optionally downscaled)
    stage 1   NudeNet -> chest/face boxes -> merged, normalised decolletage ROI
    stage 2   ROI crop -> CLIP embedding + cheap appearance features
    stage 3   logistic head -> continuous probability in [0, 1]

Stage 2/3 run only on frames that produced an ROI, so the expensive model sees
a small fraction of frames.  The output is a *continuous score*, never a
boolean, so the accept threshold is applied when intervals are built and can be
retuned without re-running any inference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import base64
import requests
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

logger = logging.getLogger(__name__)

# Bump when ROI geometry, feature extraction, or score composition changes in a
# way that invalidates previously cached observations.
CLEAVAGE_ALGORITHM_VERSION = 2

# NudeNet classes this module consumes.
_CHEST_CLASSES = ("FEMALE_BREAST_COVERED", "FEMALE_BREAST_EXPOSED")
_FEMALE_FACE = "FACE_FEMALE"
_MALE_FACE = "FACE_MALE"
_MALE_CHEST = "MALE_BREAST_EXPOSED"

_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

# Order is part of the persisted head; never reorder, only append.
HANDCRAFTED_FEATURE_NAMES = (
    "covered_score",
    "exposed_score",
    "chest_area_fraction",
    "chest_aspect",
    "face_present",
    "face_to_chest_scale",
    "male_conflict",
    "skin_fraction_upper",
    "skin_fraction_centre",
    "centre_minus_flank_luma",
    "centre_vertical_contrast",
    "skin_fraction_overall",
    # Which stage-1 source produced this ROI. Face-anchored crops are framed by
    # geometry rather than by a chest box, so their scale and centring differ
    # systematically; the head is allowed to calibrate them separately instead
    # of being forced to treat both sources as one population.
    "face_anchored",
)


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CleavageConfig:
    """Tuning surface for the cascade.

    Everything here except :attr:`threshold` participates in the scan identity,
    because it changes the observations themselves.  ``threshold`` is applied
    at interval-build time and is deliberately excluded so it can be swept
    against a cached scan.
    """

    device: str = "auto"
    proposal_model: str = "640m"          # "640m" (accurate) or "320n" (fast)
    proposal_size: int | None = None      # inferred from proposal_model
    clip_model_path: str | None = None
    head_path: str | None = None

    # Stage-1 acceptance. Low on purpose: stage 1 only proposes, it never
    # decides. Missing a proposal is unrecoverable; a spurious one costs one
    # cheap CLIP forward.
    covered_score_min: float = 0.05
    exposed_score_min: float = 0.05
    face_score_min: float = 0.25
    require_face: bool = False

    # Face-anchored proposals. NudeNet's FEMALE_BREAST_COVERED is unreliable on
    # small or crowded subjects -- measured at 0.05 on a verified positive that
    # tiling only lifted to 0.187, both under covered_score_min -- while the
    # same forward pass detects that subject's face at 0.43-0.67. The
    # decolletage sits in a stable geometric relationship to the face, so
    # projecting a box from it recovers exactly the proposals the chest path
    # drops. Costs no extra model and no extra inference: the face boxes are
    # already in the detections we ran anyway.
    face_anchor_enabled: bool = True
    face_anchor_down: float = 0.25        # gap below the chin, in face heights
    face_anchor_depth: float = 2.00       # bottom of the ROI, in face heights
    face_anchor_half_width: float = 1.15  # half-width, in face widths

    # ROI geometry, as fractions of the merged chest box height/width.
    roi_expand_up: float = 0.55
    roi_expand_down: float = 0.05
    roi_expand_side: float = 0.12
    min_roi_pixels: int = 24
    # Crowd scenes routinely carry more than three plausible subjects, and the
    # cap is applied after sorting by area, so a small true positive in a busy
    # frame was being truncated away. CLIP is the cheap stage; the cap exists to
    # bound worst-case cost, not to be selective.
    max_rois_per_frame: int = 8

    # Stage-2/3 execution.
    embed_batch_size: int = 16
    # Skip re-scoring frames that are near-identical to the previous sample.
    # Large win on film content, negligible on fast-cut music video.
    dedupe_enabled: bool = True
    dedupe_max_mean_abs_diff: float = 1.2

    # Applied at interval build time, NOT during inference.
    threshold: float = 0.55

    def resolved_proposal_size(self) -> int:
        if self.proposal_size is not None:
            return int(self.proposal_size)
        return 320 if self.proposal_model == "320n" else 640

    def identity_settings(self) -> dict[str, Any]:
        """The subset that must invalidate cached observations when changed."""
        return {
            "cleavage_algorithm_version": CLEAVAGE_ALGORITHM_VERSION,
            "proposal_model": self.proposal_model,
            "proposal_size": self.resolved_proposal_size(),
            "covered_score_min": float(self.covered_score_min),
            "exposed_score_min": float(self.exposed_score_min),
            "face_score_min": float(self.face_score_min),
            "require_face": bool(self.require_face),
            "face_anchor_enabled": bool(self.face_anchor_enabled),
            "face_anchor_down": float(self.face_anchor_down),
            "face_anchor_depth": float(self.face_anchor_depth),
            "face_anchor_half_width": float(self.face_anchor_half_width),
            "roi_expand_up": float(self.roi_expand_up),
            "roi_expand_down": float(self.roi_expand_down),
            "roi_expand_side": float(self.roi_expand_side),
            "max_rois_per_frame": int(self.max_rois_per_frame),
            "head": _head_identity(self.head_path),
        }


def _head_identity(head_path: str | None) -> str | None:
    if not head_path:
        return "heuristic"
    path = Path(head_path)
    if not path.exists():
        return "heuristic"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "unreadable"
    return str(payload.get("head_id") or payload.get("trained_at") or path.name)


# --------------------------------------------------------------------------
# stage 1: proposals
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    label: str = ""
    score: float = 0.0

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def cx(self) -> float:
        return 0.5 * (self.x0 + self.x1)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y0 + self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)


def normalise_detections(detections: Iterable[Mapping[str, Any]]) -> list[Box]:
    """Convert NudeNet output to corner boxes.

    NudeNet emits ``{"class": str, "score": float, "box": [x, y, w, h]}``.
    Some forks emit corners instead; both are accepted because a silent
    coordinate-convention mismatch would be invisible until accuracy collapsed.
    """

    boxes: list[Box] = []
    for det in detections:
        raw = det.get("box")
        if raw is None or len(raw) != 4:
            continue
        a, b, c, d = (float(v) for v in raw)
        if c <= 0.0 or d <= 0.0:
            # Degenerate as width/height; interpret as corners.
            x0, y0, x1, y1 = a, b, c, d
        else:
            x0, y0, x1, y1 = a, b, a + c, b + d
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        boxes.append(
            Box(x0, y0, x1, y1, str(det.get("class", "")), float(det.get("score", 0.0)))
        )
    return boxes


def _vertical_overlap_ratio(a: Box, b: Box) -> float:
    top = max(a.y0, b.y0)
    bottom = min(a.y1, b.y1)
    overlap = max(0.0, bottom - top)
    smaller = min(a.height, b.height)
    return overlap / smaller if smaller > 0 else 0.0


def merge_chest_boxes(boxes: Sequence[Box]) -> list[Box]:
    """Fuse per-breast detections into one chest box per person.

    NudeNet frequently emits one box per breast.  Scoring each separately would
    crop half a chest, which destroys the very cue we are looking for -- the
    cleavage line sits between them.
    """

    chest = [b for b in boxes if b.label in _CHEST_CLASSES]
    if not chest:
        return []
    chest = sorted(chest, key=lambda b: b.x0)

    merged: list[Box] = []
    used = [False] * len(chest)
    for i, box in enumerate(chest):
        if used[i]:
            continue
        group = [box]
        used[i] = True
        for j in range(i + 1, len(chest)):
            if used[j]:
                continue
            other = chest[j]
            current = group[-1]
            if _vertical_overlap_ratio(current, other) < 0.35:
                continue
            gap = other.x0 - current.x1
            reference = max(current.width, other.width)
            if gap > 0.8 * reference:
                continue
            # Reject fusing two different people standing side by side: their
            # chest boxes are far apart relative to their own size.
            if abs(other.cy - current.cy) > 0.6 * max(current.height, other.height):
                continue
            group.append(other)
            used[j] = True
        merged.append(
            Box(
                min(g.x0 for g in group),
                min(g.y0 for g in group),
                max(g.x1 for g in group),
                max(g.y1 for g in group),
                # An exposed member dominates the merged label.
                "FEMALE_BREAST_EXPOSED"
                if any(g.label == "FEMALE_BREAST_EXPOSED" for g in group)
                else "FEMALE_BREAST_COVERED",
                max(g.score for g in group),
            )
        )
    return merged


def _nearest_face(chest: Box, faces: Sequence[Box]) -> Box | None:
    """Pick the face most plausibly attached to this chest.

    A face belongs to a chest when it sits above it and is horizontally
    aligned, within a distance proportional to the chest's own size.
    """

    best: Box | None = None
    best_cost = math.inf
    for face in faces:
        if face.cy > chest.cy:
            continue
        horizontal = abs(face.cx - chest.cx)
        vertical = chest.y0 - face.y1
        if vertical < -0.5 * chest.height:
            continue
        scale = max(chest.width, 1.0)
        if horizontal > 1.2 * scale or vertical > 1.5 * max(chest.height, 1.0):
            continue
        cost = horizontal / scale + max(0.0, vertical) / max(chest.height, 1.0)
        if cost < best_cost:
            best_cost = cost
            best = face
    return best


@dataclass(frozen=True)
class Proposal:
    """One candidate decolletage region within a frame."""

    roi: Box
    chest: Box
    face: Box | None
    covered_score: float
    exposed_score: float
    male_conflict: float
    face_anchored: bool = False


def build_proposals(
    detections: Sequence[Mapping[str, Any]],
    frame_shape: tuple[int, int],
    config: CleavageConfig,
) -> list[Proposal]:
    """Turn raw NudeNet output into scale-normalised ROIs, best candidate first."""

    height, width = frame_shape[0], frame_shape[1]
    boxes = normalise_detections(detections)

    chest_boxes = [
        b
        for b in boxes
        if (b.label == "FEMALE_BREAST_COVERED" and b.score >= config.covered_score_min)
        or (b.label == "FEMALE_BREAST_EXPOSED" and b.score >= config.exposed_score_min)
    ]
    merged = merge_chest_boxes(chest_boxes)

    female_faces = [
        b for b in boxes if b.label == _FEMALE_FACE and b.score >= config.face_score_min
    ]
    male_faces = [
        b for b in boxes if b.label == _MALE_FACE and b.score >= config.face_score_min
    ]
    male_chests = [b for b in boxes if b.label == _MALE_CHEST]

    proposals: list[Proposal] = []
    for chest in merged:
        face = _nearest_face(chest, female_faces)
        if face is None and config.require_face:
            continue

        # A male-labelled face or bare male chest on the same body is the
        # single most common source of false positives on shirtless men.
        male_face = _nearest_face(chest, male_faces)
        male_conflict = 0.0
        if male_face is not None and face is None:
            male_conflict = male_face.score
        for mc in male_chests:
            if _iou(mc, chest) > 0.4:
                male_conflict = max(male_conflict, mc.score)

        roi = _expand_roi(chest, (height, width), config)
        if roi is None:
            continue

        covered = chest.score if chest.label == "FEMALE_BREAST_COVERED" else 0.0
        exposed = chest.score if chest.label == "FEMALE_BREAST_EXPOSED" else 0.0
        proposals.append(
            Proposal(
                roi=roi,
                chest=chest,
                face=face,
                covered_score=covered,
                exposed_score=exposed,
                male_conflict=male_conflict,
            )
        )

    # Second stage-1 source: project an ROI from each female face that the
    # chest path did not already cover. This is what recovers subjects whose
    # FEMALE_BREAST_COVERED box never fires -- small figures in crowds, which
    # is most of a dance sequence.
    if config.face_anchor_enabled:
        existing = [p.roi for p in proposals]
        # A face already attached to a chest box describes a person stage 1
        # localised properly; re-proposing from geometry would only duplicate
        # the CLIP forward on a worse-framed crop.
        claimed = [p.face for p in proposals if p.face is not None]
        for face in female_faces:
            if any(face is other for other in claimed):
                continue
            roi = _face_anchored_roi(face, (height, width), config)
            if roi is None:
                continue
            if any(_iou(roi, other) > 0.35 for other in existing):
                continue

            male_conflict = 0.0
            for mc in male_chests:
                if _iou(mc, roi) > 0.4:
                    male_conflict = max(male_conflict, mc.score)

            proposals.append(
                Proposal(
                    roi=roi,
                    # No chest box exists on this path, so the ROI stands in for
                    # it: the geometry features then describe the region that was
                    # actually cropped rather than a box that was never detected.
                    chest=roi,
                    face=face,
                    covered_score=0.0,
                    exposed_score=0.0,
                    male_conflict=male_conflict,
                    face_anchored=True,
                )
            )
            existing.append(roi)

    # Larger regions carry more pixels and more reliable evidence.
    proposals.sort(key=lambda p: p.roi.area, reverse=True)
    return proposals[: max(1, config.max_rois_per_frame)]


def _iou(a: Box, b: Box) -> float:
    x0 = max(a.x0, b.x0)
    y0 = max(a.y0, b.y0)
    x1 = min(a.x1, b.x1)
    y1 = min(a.y1, b.y1)
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def _face_anchored_roi(
    face: Box, frame_shape: tuple[int, int], config: CleavageConfig
) -> Box | None:
    """Project a decolletage ROI from a face box.

    A face is the most reliably detected part of a clothed person, and the
    neckline sits at a predictable offset below it. This is deliberately
    generous: stage 1 only proposes, and a spurious ROI costs one CLIP forward
    while a missing one is unrecoverable.
    """

    height, width = frame_shape
    fh = face.height
    fw = face.width
    if fh <= 0 or fw <= 0:
        return None

    centre_x = face.cx
    y0 = face.y1 + config.face_anchor_down * fh
    y1 = face.y1 + config.face_anchor_depth * fh
    x0 = centre_x - config.face_anchor_half_width * fw
    x1 = centre_x + config.face_anchor_half_width * fw

    x0 = max(0.0, min(x0, width - 1.0))
    y0 = max(0.0, min(y0, height - 1.0))
    x1 = max(0.0, min(x1, float(width)))
    y1 = max(0.0, min(y1, float(height)))

    if x1 - x0 < config.min_roi_pixels or y1 - y0 < config.min_roi_pixels:
        return None
    return Box(x0, y0, x1, y1, _FEMALE_FACE, face.score)


def _expand_roi(
    chest: Box, frame_shape: tuple[int, int], config: CleavageConfig
) -> Box | None:
    """Grow a chest box upward into the neck/collarbone region.

    Cleavage evidence lives at the *top* of the chest box and just above it.
    Expanding upward far more than downward keeps the crop dominated by the
    region that decides the label, which is what lets a small head learn from
    few examples.
    """

    height, width = frame_shape
    h = chest.height
    w = chest.width
    if h <= 0 or w <= 0:
        return None

    x0 = chest.x0 - config.roi_expand_side * w
    x1 = chest.x1 + config.roi_expand_side * w
    y0 = chest.y0 - config.roi_expand_up * h
    y1 = chest.y1 + config.roi_expand_down * h

    x0 = max(0.0, min(x0, width - 1.0))
    y0 = max(0.0, min(y0, height - 1.0))
    x1 = max(0.0, min(x1, float(width)))
    y1 = max(0.0, min(y1, float(height)))

    if x1 - x0 < config.min_roi_pixels or y1 - y0 < config.min_roi_pixels:
        return None
    return Box(x0, y0, x1, y1, chest.label, chest.score)


def crop_roi(frame_bgr: np.ndarray, roi: Box) -> np.ndarray:
    x0 = int(math.floor(roi.x0))
    y0 = int(math.floor(roi.y0))
    x1 = int(math.ceil(roi.x1))
    y1 = int(math.ceil(roi.y1))
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(frame_bgr.shape[1], max(x1, x0 + 1))
    y1 = min(frame_bgr.shape[0], max(y1, y0 + 1))
    return frame_bgr[y0:y1, x0:x1]


# --------------------------------------------------------------------------
# cheap appearance features
# --------------------------------------------------------------------------


def _skin_mask(crop_bgr: np.ndarray) -> np.ndarray:
    """Conservative YCrCb skin mask.

    This is deliberately treated as a weak signal.  Coloured powder, stage
    lighting and warm-graded footage all break skin-colour rules, and the
    previous implementation's false positives are consistent with trusting a
    mask like this outright.  Here it is one input feature among many and the
    trained head decides how much it is worth.
    """

    import cv2

    ycrcb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2YCrCb)
    cr = ycrcb[:, :, 1].astype(np.int16)
    cb = ycrcb[:, :, 2].astype(np.int16)
    mask = (cr >= 133) & (cr <= 180) & (cb >= 77) & (cb <= 127)
    return mask


def handcrafted_features(
    crop_bgr: np.ndarray, proposal: Proposal, frame_shape: tuple[int, int]
) -> np.ndarray:
    """Cheap scalars describing the ROI, in HANDCRAFTED_FEATURE_NAMES order."""

    import cv2

    height, width = frame_shape[0], frame_shape[1]
    frame_area = float(max(1, height * width))

    if crop_bgr.size == 0:
        return np.zeros(len(HANDCRAFTED_FEATURE_NAMES), dtype=np.float32)

    small = cv2.resize(crop_bgr, (64, 64), interpolation=cv2.INTER_AREA)
    mask = _skin_mask(small)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

    upper = mask[:32, :]
    centre = mask[:, 22:42]
    centre_luma = float(grey[:, 22:42].mean())
    flank_luma = float(np.concatenate([grey[:, :22], grey[:, 42:]], axis=1).mean())

    # A cleavage line is a narrow dark vertical seam: high row-to-row stability
    # combined with a local darkening relative to the flanks.
    centre_col = grey[:, 26:38]
    vertical_contrast = float(centre_col.std(axis=0).mean())

    chest = proposal.chest
    face = proposal.face
    face_scale = 0.0
    if face is not None and chest.height > 0:
        face_scale = float(face.height / chest.height)

    values = [
        proposal.covered_score,
        proposal.exposed_score,
        chest.area / frame_area,
        chest.width / chest.height if chest.height > 0 else 0.0,
        1.0 if face is not None else 0.0,
        face_scale,
        proposal.male_conflict,
        float(upper.mean()),
        float(centre.mean()),
        (centre_luma - flank_luma) / 255.0,
        vertical_contrast / 255.0,
        float(mask.mean()),
        1.0 if proposal.face_anchored else 0.0,
    ]
    return np.asarray(values, dtype=np.float32)


# --------------------------------------------------------------------------
# stage 2: embedding
# --------------------------------------------------------------------------


DEFAULT_CLIP_REPO = "Qdrant/clip-ViT-B-32-vision"
DEFAULT_CLIP_FILE = "model.onnx"


class ClipEmbedder:
    """CLIP ViT-B/32 image tower over ONNX Runtime.

    A frozen general-purpose encoder plus a linear head is the right shape for
    this problem: a few hundred labels are nowhere near enough to fine-tune a
    vision model, but they are ample to fit 500-odd coefficients on top of
    features that already separate clothing styles.
    """

    embedding_dim = 512

    def __init__(self, model_path: str | None = None, device: str = "auto") -> None:
        import onnxruntime as ort

        resolved = model_path or self._download()
        providers = ["CPUExecutionProvider"]
        if device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            resolved, sess_options=options, providers=providers
        )
        self.input_name = self.session.get_inputs()[0].name
        self.model_path = resolved
        logger.info(
            "CLIP embedder active on %s (%s)",
            self.session.get_providers()[0],
            os.path.basename(resolved),
        )

    @staticmethod
    def _download() -> str:
        from huggingface_hub import hf_hub_download

        try:
            return hf_hub_download(
                DEFAULT_CLIP_REPO, DEFAULT_CLIP_FILE, local_files_only=True
            )
        except Exception:
            return hf_hub_download(DEFAULT_CLIP_REPO, DEFAULT_CLIP_FILE)

    @staticmethod
    def preprocess(crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        import cv2

        batch = np.empty((len(crops_bgr), 3, 224, 224), dtype=np.float32)
        for index, crop in enumerate(crops_bgr):
            resized = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            rgb = (rgb - _CLIP_MEAN) / _CLIP_STD
            batch[index] = np.transpose(rgb, (2, 0, 1))
        return batch

    def embed(self, crops_bgr: Sequence[np.ndarray], batch_size: int = 16) -> np.ndarray:
        if not crops_bgr:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        chunks: list[np.ndarray] = []
        for start in range(0, len(crops_bgr), batch_size):
            block = crops_bgr[start : start + batch_size]
            outputs = self.session.run(None, {self.input_name: self.preprocess(block)})
            vectors = np.asarray(outputs[0], dtype=np.float32)
            if vectors.ndim == 3:
                # Some exports return the full token sequence; take CLS.
                vectors = vectors[:, 0, :]
            chunks.append(vectors)
        stacked = np.concatenate(chunks, axis=0)
        norms = np.linalg.norm(stacked, axis=1, keepdims=True)
        return stacked / np.maximum(norms, 1e-8)


# --------------------------------------------------------------------------
# stage 3: head
# --------------------------------------------------------------------------


class CleavageHead:
    """Scores a (CLIP embedding, handcrafted features) pair.

    Two modes. ``learned`` uses coefficients fitted by tools/train_head.py.
    ``heuristic`` is the cold-start fallback so the pipeline is usable before
    any labelling exists -- it is explicitly weaker and says so in the logs.
    """

    def __init__(self, payload: Mapping[str, Any] | None) -> None:
        self.mode = "heuristic"
        self.uses_embedding = False
        if payload is None:
            return
        try:
            self.mean = np.asarray(payload["mean"], dtype=np.float32)
            self.scale = np.asarray(payload["scale"], dtype=np.float32)
            self.coef = np.asarray(payload["coef"], dtype=np.float32).ravel()
            self.intercept = float(payload["intercept"])
            self.uses_embedding = bool(payload.get("uses_embedding", True))
            self.feature_names = tuple(payload.get("handcrafted_features", HANDCRAFTED_FEATURE_NAMES))
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning("Unusable cleavage head (%s); falling back to heuristic.", exc)
            return
        if self.feature_names != tuple(HANDCRAFTED_FEATURE_NAMES):
            logger.warning(
                "Head was trained on a different feature set; falling back to heuristic."
            )
            return
        if self.coef.shape[0] != self.mean.shape[0]:
            logger.warning("Head coefficient/mean length mismatch; falling back to heuristic.")
            return
        self.mode = "learned"

    @classmethod
    def load(cls, path: str | os.PathLike[str] | None) -> "CleavageHead":
        if not path:
            return cls(None)
        candidate = Path(path)
        if not candidate.exists():
            logger.warning("Cleavage head %s not found; using heuristic scoring.", candidate)
            return cls(None)
        try:
            return cls(json.loads(candidate.read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            logger.warning("Cleavage head %s unreadable (%s).", candidate, exc)
            return cls(None)

    def score(self, embeddings: np.ndarray, features: np.ndarray) -> np.ndarray:
        if features.size == 0:
            return np.zeros((0,), dtype=np.float32)
        if self.mode == "learned":
            if self.uses_embedding:
                stacked = np.concatenate([embeddings, features], axis=1)
            else:
                stacked = features
            standardised = (stacked - self.mean) / np.maximum(self.scale, 1e-6)
            logits = standardised @ self.coef + self.intercept
            return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
        return self._heuristic(features)

    @staticmethod
    def _heuristic(features: np.ndarray) -> np.ndarray:
        """Cold-start score. Monotone in the signals that plausibly matter.

        This is not a substitute for training; it exists so a fresh install
        produces something better than the old boolean while labels are being
        collected.
        """

        index = {name: i for i, name in enumerate(HANDCRAFTED_FEATURE_NAMES)}
        exposed = features[:, index["exposed_score"]]
        covered = features[:, index["covered_score"]]
        skin_upper = features[:, index["skin_fraction_upper"]]
        skin_centre = features[:, index["skin_fraction_centre"]]
        contrast = features[:, index["centre_vertical_contrast"]]
        male = features[:, index["male_conflict"]]
        face = features[:, index["face_present"]]

        evidence = (
            1.9 * np.clip(skin_centre, 0.0, 1.0)
            + 1.1 * np.clip(skin_upper, 0.0, 1.0)
            + 1.4 * np.clip(contrast * 6.0, 0.0, 1.0)
            + 0.9 * np.clip(exposed * 2.0, 0.0, 1.0)
            + 0.4 * np.clip(covered, 0.0, 1.0)
            + 0.3 * face
            - 2.2 * np.clip(male, 0.0, 1.0)
            - 2.6
        )
        return (1.0 / (1.0 + np.exp(-evidence))).astype(np.float32)


# --------------------------------------------------------------------------
# orchestration
# --------------------------------------------------------------------------


@dataclass
class FrameScore:
    score: float
    roi: tuple[float, float, float, float] | None = None
    proposal_count: int = 0
    reused: bool = False
    prominence: dict | None = None



class LLMCleavageHead:
    """Scores a crop directly using an LM Studio compatible Vision LLM API."""

    def __init__(self, endpoint_url: str) -> None:
        self.endpoint_url = endpoint_url
        self.mode = "learned"
        self.uses_embedding = False

    def score_crops(self, crops: list[np.ndarray]) -> tuple[list[float], list[dict | None]]:
        scores: list[float] = []
        extra: list[dict | None] = []
        import cv2
        for crop in crops:
            success, buffer = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if not success:
                scores.append(0.0)
                extra.append(None)
                continue
            b64_img = base64.b64encode(buffer).decode("utf-8")

            prompt = (
                "You are an AI tasked with analyzing images to detect and score cleavage prominence. "
                "Output ONLY a valid JSON object with the following schema: "
                "{"
                "  \"score\": <float between 0.0 and 1.0 representing the likelihood/confidence of visible cleavage>,"
                "  \"prominence_metrics\": {"
                "    \"visibility\": \"none\" | \"low\" | \"medium\" | \"high\","
                "    \"depth\": \"none\" | \"shallow\" | \"deep\","
                "    \"clothing_type\": \"unknown\" | \"closed\" | \"plunge\" | \"bikini\" | \"other\","
                "    \"shot_scale\": \"close-up\" | \"medium\" | \"wide\""
                "  }"
                "}"
            )

            payload = {
                "model": "local-model",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}}
                        ]
                    }
                ],
                "temperature": 0.0
            }

            try:
                response = requests.post(self.endpoint_url, json=payload, timeout=30)
                if response.status_code != 200:
                    logger.error("LLM API returned %d: %s", response.status_code, response.text)
                response.raise_for_status()
                data = response.json()
                content = data["choices"][0]["message"]["content"].strip()
                if content.startswith("```json"):
                    content = content[7:]
                elif content.startswith("```"):
                    content = content[3:]
                if content.endswith("```"):
                    content = content[:-3]
                content = content.strip()
                result = json.loads(content)
                score = float(result.get("score", 0.0))
                metrics = result.get("prominence_metrics")
                scores.append(score)
                extra.append(metrics)
            except Exception as e:
                logger.error("LLM scoring failed: %s", e)
                scores.append(0.0)
                extra.append(None)
        return scores, extra


class CleavageDetector:
    """Runs the full cascade over batches of decoded frames."""

    def __init__(
        self,
        config: CleavageConfig,
        proposal_detector: Any,
        embedder: Any | None = None,
        head: CleavageHead | None = None,
    ) -> None:
        self.config = config
        self.proposals = proposal_detector
        self.embedder = embedder
        self.head = head if head is not None else CleavageHead.load(config.head_path)
        self._previous_small: np.ndarray | None = None
        self._previous_score: FrameScore | None = None
        if self.head.mode == "heuristic":
            logger.warning(
                "Cleavage head is heuristic (no trained model loaded). Accuracy will be "
                "materially worse than a trained head; run tools/train_head.py."
            )
        if self.head.mode == "learned" and self.head.uses_embedding and embedder is None:
            raise ValueError("trained head expects CLIP embeddings but no embedder was provided")

    # -- dedupe ---------------------------------------------------------
    def _is_duplicate(self, frame_bgr: np.ndarray) -> bool:
        """Compare against the last *scored* frame, not the last frame seen.

        Comparing against the immediately preceding frame would let a slow pan
        chain indefinitely: every consecutive pair is near-identical while the
        first and last frames share nothing. Anchoring on the last frame that
        was actually scored bounds the accumulated drift.
        """

        if not self.config.dedupe_enabled:
            return False
        import cv2

        small = cv2.resize(frame_bgr, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
        if self._previous_small is None:
            self._previous_small = small
            return False
        diff = float(np.abs(small - self._previous_small).mean())
        if diff < self.config.dedupe_max_mean_abs_diff:
            return True
        self._previous_small = small
        return False

    # -- main entry point ----------------------------------------------
    def score_frames(self, frames_bgr: Sequence[np.ndarray]) -> list[FrameScore]:
        """Score a batch of frames. Returns one FrameScore per input frame."""

        if not frames_bgr:
            return []

        results: list[FrameScore] = [FrameScore(0.0) for _ in frames_bgr]

        # Stage 0: skip frames indistinguishable from the last scored frame.
        # A duplicate inside this batch cannot be resolved yet -- the frame it
        # copies has not been scored -- so record a pointer and fill it in
        # afterwards.
        active_indices: list[int] = []
        copies_from: list[int | None] = [None] * len(frames_bgr)
        last_scored: int | None = None
        for index, frame in enumerate(frames_bgr):
            if self._is_duplicate(frame):
                if last_scored is not None:
                    copies_from[index] = last_scored
                    continue
                if self._previous_score is not None:
                    previous = self._previous_score
                    results[index] = FrameScore(
                        previous.score, previous.roi, previous.proposal_count, True, previous.prominence
                    )
                    continue
            active_indices.append(index)
            last_scored = index

        if active_indices:
            active_frames = [frames_bgr[i] for i in active_indices]
            detections = self._detect(active_frames)

            crops: list[np.ndarray] = []
            features: list[np.ndarray] = []
            owners: list[int] = []          # index into results
            rois: list[Box] = []

            for local, frame_index in enumerate(active_indices):
                frame = frames_bgr[frame_index]
                shape = (frame.shape[0], frame.shape[1])
                proposals = build_proposals(detections[local], shape, self.config)
                results[frame_index].proposal_count = len(proposals)
                for proposal in proposals:
                    crop = crop_roi(frame, proposal.roi)
                    if crop.size == 0:
                        continue
                    crops.append(crop)
                    features.append(handcrafted_features(crop, proposal, shape))
                    owners.append(frame_index)
                    rois.append(proposal.roi)

            if crops:
                if isinstance(self.head, LLMCleavageHead):
                    scores, extra = self.head.score_crops(crops)
                    for owner, score, roi, ext in zip(owners, scores, rois, extra):
                        if float(score) > results[owner].score:
                            results[owner] = FrameScore(
                                float(score), roi.as_tuple(), results[owner].proposal_count, prominence=ext
                            )
                else:
                    feature_matrix = np.stack(features, axis=0)
                    if getattr(self.head, "uses_embedding", False) and self.embedder is not None:
                        embeddings = self.embedder.embed(crops, self.config.embed_batch_size)
                    else:
                        embeddings = np.zeros((len(crops), 0), dtype=np.float32)
                    scores = self.head.score(embeddings, feature_matrix)

                    for owner, score, roi in zip(owners, scores, rois):
                        if float(score) > results[owner].score:
                            results[owner] = FrameScore(
                                float(score), roi.as_tuple(), results[owner].proposal_count
                            )

        for index, source in enumerate(copies_from):
            if source is not None:
                origin = results[source]
                results[index] = FrameScore(
                    origin.score, origin.roi, origin.proposal_count, True, origin.prominence
                )

        if active_indices:
            self._previous_score = results[active_indices[-1]]
        return results

    def _detect(self, frames: Sequence[np.ndarray]) -> list[list[Mapping[str, Any]]]:
        detector = self.proposals
        if len(frames) > 1 and hasattr(detector, "detect_batch"):
            return list(detector.detect_batch(frames))
        return [list(detector.detect(frame)) for frame in frames]


def build_detector(
    config: CleavageConfig, proposal_detector: Any
) -> CleavageDetector:
    """Assemble a detector, loading CLIP only when the head actually needs it."""

    head = CleavageHead.load(config.head_path)
    embedder = None
    if head.mode == "learned" and head.uses_embedding:
        embedder = ClipEmbedder(config.clip_model_path, config.device)
    return CleavageDetector(config, proposal_detector, embedder, head)
