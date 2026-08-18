"""Stage-1 proposal model: NudeNet ONNX (YOLOv8 head), run directly.

Deliberately does not import the ``nudenet`` package. That package exposes its
pre/post-processing only as private helpers (``_read_image``/``_postprocess``),
and the stage-3 head is fitted on crops produced by *this* code path. If the
two ever disagreed on letterboxing or box convention, the head would silently
score a different distribution than it trained on -- the exact class of failure
that is invisible until accuracy quietly collapses. Owning ~80 lines of
well-understood YOLOv8 decode is cheaper than that risk.

Emits exactly the dict shape the cascade consumes:
``{"class": str, "score": float, "box": [x, y, w, h]}``
"""

from __future__ import annotations

import logging
import os

import numpy as np

logger = logging.getLogger(__name__)

LABELS = [
    "FEMALE_GENITALIA_COVERED",
    "FACE_FEMALE",
    "BUTTOCKS_EXPOSED",
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_BREAST_EXPOSED",
    "ANUS_EXPOSED",
    "FEET_EXPOSED",
    "BELLY_COVERED",
    "FEET_COVERED",
    "ARMPITS_COVERED",
    "ARMPITS_EXPOSED",
    "FACE_MALE",
    "BELLY_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "ANUS_COVERED",
    "FEMALE_BREAST_COVERED",
    "BUTTOCKS_COVERED",
]


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45) -> list[int]:
    if len(boxes) == 0:
        return []
    x0, y0, x1, y1 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x1 - x0) * (y1 - y0)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        current = order[0]
        keep.append(int(current))
        if order.size == 1:
            break
        rest = order[1:]
        xx0 = np.maximum(x0[current], x0[rest])
        yy0 = np.maximum(y0[current], y0[rest])
        xx1 = np.minimum(x1[current], x1[rest])
        yy1 = np.minimum(y1[current], y1[rest])
        inter = np.maximum(0.0, xx1 - xx0) * np.maximum(0.0, yy1 - yy0)
        iou = inter / (areas[current] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_threshold]
    return keep


DEFAULT_REPO = "zhangsongbo365/nudenet_onnx"


def resolve_model(prefer_model: str = "640m", explicit: str | None = None) -> tuple[str, int]:
    """Return (path, target_size) for the requested proposal model."""

    if explicit:
        return explicit, 320 if "320" in os.path.basename(explicit) else 640
    filename = "320n.onnx" if prefer_model == "320n" else "640m.onnx"
    size = 320 if prefer_model == "320n" else 640
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(DEFAULT_REPO, filename, local_files_only=True), size
    except Exception:
        return hf_hub_download(DEFAULT_REPO, filename), size


class NudeNetOnnx:
    """Letterboxes to a top-left padded square, then runs the YOLOv8 graph."""

    def __init__(self, model_path: str, target_size: int = 640, device: str = "auto",
                 score_threshold: float = 0.15) -> None:
        import onnxruntime as ort

        providers = ["CPUExecutionProvider"]
        if device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(model_path, sess_options=options, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.target_size = target_size
        self.score_threshold = score_threshold

    def _preprocess(self, image_bgr: np.ndarray):
        import cv2

        height, width = image_bgr.shape[:2]
        side = max(height, width)
        square = np.zeros((side, side, 3), dtype=np.uint8)
        square[:height, :width] = image_bgr
        blob = cv2.dnn.blobFromImage(
            square, 1 / 255.0, (self.target_size, self.target_size), (0, 0, 0), swapRB=True
        )
        return blob, side / self.target_size

    def detect(self, image_bgr: np.ndarray) -> list[dict]:
        blob, ratio = self._preprocess(image_bgr)
        raw = self.session.run(None, {self.input_name: blob})[0]
        predictions = np.squeeze(raw).T                       # [N, 4 + classes]
        class_scores = predictions[:, 4:]
        confidences = class_scores.max(axis=1)
        keep = confidences >= self.score_threshold
        if not keep.any():
            return []
        predictions = predictions[keep]
        confidences = confidences[keep]
        class_ids = class_scores[keep].argmax(axis=1)

        cx, cy, w, h = (predictions[:, i] for i in range(4))
        corners = np.stack(
            [(cx - w / 2) * ratio, (cy - h / 2) * ratio,
             (cx + w / 2) * ratio, (cy + h / 2) * ratio],
            axis=1,
        )

        results = []
        for class_id in np.unique(class_ids):
            mask = class_ids == class_id
            subset = corners[mask]
            subset_scores = confidences[mask]
            for index in _nms(subset, subset_scores):
                x0, y0, x1, y1 = subset[index]
                results.append(
                    {
                        "class": LABELS[int(class_id)],
                        "score": float(subset_scores[index]),
                        "box": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
                    }
                )
        return results

    def detect_batch(self, images) -> list[list[dict]]:
        return [self.detect(image) for image in images]
