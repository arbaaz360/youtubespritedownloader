"""InsightFace based face detection and recognition.

This module deliberately loads the SCRFD and ArcFace ONNX files directly.  It
does not ask InsightFace to download a model pack, which keeps scans local and
makes the selected ONNX Runtime execution providers observable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any, Literal, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray


LOGGER = logging.getLogger(__name__)

DeviceName = Literal["auto", "cuda", "tensorrt", "cpu"]
ImageBGR = NDArray[np.uint8]
Embedding = NDArray[np.float32]


class FaceEngineError(RuntimeError):
    """Base error raised by the face-recognition engine."""


class FaceEngineDependencyError(FaceEngineError):
    """Raised when a required runtime package is unavailable."""


class FaceModelError(FaceEngineError):
    """Raised when suitable local SCRFD/ArcFace models cannot be loaded."""


class ReferenceFaceError(FaceEngineError):
    """Raised when no usable target face can be built from the references."""


@dataclass(frozen=True, slots=True)
class FaceEngineConfig:
    """Configuration for :class:`FaceEngine`.

    ``recognition_threshold`` is cosine similarity: larger values require a
    closer identity match.  A value suitable for one model or dataset should
    not be assumed to be calibrated for another.
    """

    model_root: Path
    model_name: str = "buffalo_l"
    device: DeviceName = "auto"
    gpu_device_id: int = 0
    detection_size: tuple[int, int] = (640, 640)
    detection_threshold: float = 0.50
    recognition_threshold: float = 0.45
    min_face_pixels: int = 32
    max_detected_faces: int = 0
    allow_cpu_fallback: bool = False
    provider_options: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    detection_model: Path | None = None
    recognition_model: Path | None = None
    debug_dir: Path | None = None
    debug_similarity_margin: float = 0.05
    debug_max_frames: int = 50

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_root", Path(self.model_root).expanduser())
        if self.detection_model is not None:
            object.__setattr__(
                self, "detection_model", Path(self.detection_model).expanduser()
            )
        if self.recognition_model is not None:
            object.__setattr__(
                self, "recognition_model", Path(self.recognition_model).expanduser()
            )
        if self.debug_dir is not None:
            object.__setattr__(self, "debug_dir", Path(self.debug_dir).expanduser())

        normalized_device = str(self.device).lower()
        if normalized_device not in {"auto", "cuda", "tensorrt", "cpu"}:
            raise ValueError("device must be auto, cuda, tensorrt, or cpu")
        object.__setattr__(self, "device", normalized_device)

        width, height = self.detection_size
        if width <= 0 or height <= 0:
            raise ValueError("detection_size dimensions must be positive")
        if not 0.0 <= self.detection_threshold <= 1.0:
            raise ValueError("detection_threshold must be between 0 and 1")
        if not -1.0 <= self.recognition_threshold <= 1.0:
            raise ValueError("recognition_threshold must be between -1 and 1")
        if self.min_face_pixels < 1:
            raise ValueError("min_face_pixels must be at least 1")
        if self.max_detected_faces < 0:
            raise ValueError("max_detected_faces cannot be negative")
        if self.gpu_device_id < 0:
            raise ValueError("gpu_device_id cannot be negative")
        if self.debug_similarity_margin < 0.0:
            raise ValueError("debug_similarity_margin cannot be negative")
        if self.debug_max_frames < 0:
            raise ValueError("debug_max_frames cannot be negative")


@dataclass(frozen=True, slots=True)
class FaceModelPaths:
    detection: Path
    recognition: Path

    def as_dict(self) -> dict[str, str]:
        return {
            "detection": str(self.detection),
            "recognition": str(self.recognition),
        }


@dataclass(frozen=True, slots=True)
class ProviderSelection:
    """Requested and session-reported ONNX Runtime providers."""

    requested_device: DeviceName
    available: tuple[str, ...]
    requested_order: tuple[str, ...]
    detector_active: tuple[str, ...]
    recognizer_active: tuple[str, ...]
    selected: str
    gpu_active: bool
    fallback_used: bool
    warnings: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "requested_device": self.requested_device,
            "available": list(self.available),
            "requested_order": list(self.requested_order),
            "detector_active": list(self.detector_active),
            "recognizer_active": list(self.recognizer_active),
            "selected": self.selected,
            "gpu_active": self.gpu_active,
            "fallback_used": self.fallback_used,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class FaceBox:
    left: float
    top: float
    right: float
    bottom: float

    @property
    def width(self) -> float:
        return max(0.0, self.right - self.left)

    @property
    def height(self) -> float:
        return max(0.0, self.bottom - self.top)

    @property
    def area(self) -> float:
        return self.width * self.height

    def as_list(self) -> list[float]:
        return [self.left, self.top, self.right, self.bottom]


@dataclass(frozen=True, slots=True)
class ReferenceEmbedding:
    source: Path
    embedding: Embedding
    face_box: FaceBox
    detection_score: float


@dataclass(frozen=True, slots=True)
class RejectedReference:
    source: Path
    reason: str


@dataclass(frozen=True, slots=True)
class ReferenceLoadResult:
    references: dict[str, tuple[ReferenceEmbedding, ...]]
    rejected: tuple[RejectedReference, ...]
    warnings: tuple[str, ...]

    @property
    def count(self) -> int:
        return sum(len(refs) for refs in self.references.values())


@dataclass(frozen=True, slots=True)
class FaceObservation:
    box: FaceBox
    detection_score: float
    similarities: dict[str, float]
    matched_reference_indices: dict[str, int]
    matches: dict[str, bool]
    eligible: bool

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """Tuple alias convenient for persisted temporal observations."""
        return (self.box.left, self.box.top, self.box.right, self.box.bottom)

    @property
    def det_score(self) -> float:
        return self.detection_score

    def as_dict(self) -> dict[str, object]:
        return {
            "box": self.box.as_list(),
            "detection_score": self.detection_score,
            "similarities": self.similarities,
            "matched_reference_indices": self.matched_reference_indices,
            "matches": self.matches,
            "eligible": self.eligible,
        }


@dataclass(frozen=True, slots=True)
class FrameAnalysis:
    timestamp_s: float
    phase: str
    faces: tuple[FaceObservation, ...]
    targets_present: dict[str, bool]
    max_similarities: dict[str, float | None]
    match_counts: dict[str, int]
    debug_frame: Path | None = None
    detection_seconds: float = 0.0
    recognition_seconds: float = 0.0

    @property
    def best_faces(self) -> dict[str, FaceObservation | None]:
        """Faces that produced ``max_similarities`` for each target."""
        best = {}
        for target in self.targets_present:
            eligible = [f for f in self.faces if target in f.similarities]
            best[target] = max(eligible, key=lambda f: f.similarities[target]) if eligible else None
        return best

    def as_dict(self) -> dict[str, object]:
        return {
            "timestamp_s": self.timestamp_s,
            "phase": self.phase,
            "targets_present": self.targets_present,
            "max_similarities": self.max_similarities,
            "match_counts": self.match_counts,
            "faces": [face.as_dict() for face in self.faces],
            "debug_frame": str(self.debug_frame) if self.debug_frame else None,
            "detection_seconds": self.detection_seconds,
            "recognition_seconds": self.recognition_seconds,
        }


@dataclass(frozen=True, slots=True)
class FaceEngineReport:
    models: FaceModelPaths
    providers: ProviderSelection
    insightface_version: str
    reference_count: int
    debug_frames_saved: int
    detection_threshold: float
    recognition_threshold: float
    min_face_pixels: int
    warnings: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "models": self.models.as_dict(),
            "providers": self.providers.as_dict(),
            "insightface_version": self.insightface_version,
            "reference_count": self.reference_count,
            "debug_frames_saved": self.debug_frames_saved,
            "detection_threshold": self.detection_threshold,
            "recognition_threshold": self.recognition_threshold,
            "threshold_semantics": (
                "cosine similarity; higher is a stricter identity match"
            ),
            "min_face_pixels": self.min_face_pixels,
            "warnings": list(self.warnings),
        }


class FaceEngine:
    """Local SCRFD detector plus ArcFace recognizer.

    InsightFace 0.7.3's SCRFD and ArcFaceONNX APIs are used with explicit ONNX
    Runtime sessions.  ``providers`` reports what both model sessions actually
    registered; it should be shown to users rather than inferred from the
    presence of an NVIDIA driver.
    """

    def __init__(self, config: FaceEngineConfig) -> None:
        self.config = config
        cv2, ort, insightface_version, face_type, scrfd_type, arcface_type = (
            _load_runtime_dependencies()
        )
        self._cv2 = cv2
        self._face_type = face_type
        self._insightface_version = insightface_version
        self._lock = threading.RLock()
        self._warnings: list[str] = []
        self._references: dict[str, tuple[ReferenceEmbedding, ...]] = {}
        self._reference_matrices: dict[str, NDArray[np.float32]] = {}
        self._debug_frames_saved = 0
        self._debug_disabled = False
        if insightface_version != "0.7.3":
            self._warnings.append(
                "This engine targets InsightFace 0.7.3 APIs, but the loaded "
                f"package reports version {insightface_version}."
            )

        self.model_paths = resolve_model_paths(config)
        requested, selection_warnings = _choose_providers(
            tuple(ort.get_available_providers()), config
        )
        self._warnings.extend(selection_warnings)
        provider_options: list[dict[str, str]] = []
        for provider in requested:
            options = dict(config.provider_options.get(provider, {}))
            if provider in {"CUDAExecutionProvider", "TensorrtExecutionProvider"}:
                options.setdefault("device_id", str(config.gpu_device_id))
            provider_options.append(options)

        try:
            detector_session = ort.InferenceSession(
                str(self.model_paths.detection),
                providers=list(requested),
                provider_options=provider_options,
            )
            recognizer_session = ort.InferenceSession(
                str(self.model_paths.recognition),
                providers=list(requested),
                provider_options=provider_options,
            )
            # InsightFace 0.7.3's generic ModelRouter represents SCRFD using its
            # older RetinaFace wrapper.  Constructing the public SCRFD and
            # ArcFaceONNX classes around explicit sessions keeps the model type
            # unambiguous while retaining the package's preprocessing APIs.
            self._detector = scrfd_type(
                model_file=str(self.model_paths.detection), session=detector_session
            )
            self._recognizer = arcface_type(
                model_file=str(self.model_paths.recognition),
                session=recognizer_session,
            )
        except Exception as exc:
            raise FaceModelError(
                "Could not initialize the local InsightFace ONNX models. "
                f"Detection={self.model_paths.detection}; "
                f"recognition={self.model_paths.recognition}: {exc}"
            ) from exc

        _verify_model_task(self._detector, "detection", self.model_paths.detection)
        _verify_model_task(
            self._recognizer, "recognition", self.model_paths.recognition
        )

        detector_active = _session_providers(self._detector)
        recognizer_active = _session_providers(self._recognizer)
        self.providers = _verify_provider_selection(
            config=config,
            available=tuple(ort.get_available_providers()),
            requested=requested,
            detector_active=detector_active,
            recognizer_active=recognizer_active,
            initial_warnings=selection_warnings,
        )
        for warning in self.providers.warnings:
            if warning not in self._warnings:
                self._warnings.append(warning)

        ctx_id = config.gpu_device_id if self.providers.gpu_active else -1
        try:
            self._detector.prepare(
                ctx_id,
                input_size=config.detection_size,
                det_thresh=config.detection_threshold,
            )
            self._recognizer.prepare(ctx_id)
        except Exception as exc:
            raise FaceModelError(f"InsightFace model preparation failed: {exc}") from exc

        LOGGER.info("ONNX Runtime providers available: %s", self.providers.available)
        LOGGER.info("InsightFace version: %s", self._insightface_version)
        LOGGER.info(
            "Detector providers: %s; recognizer providers: %s",
            self.providers.detector_active,
            self.providers.recognizer_active,
        )
        LOGGER.info("Selected inference provider: %s", self.providers.selected)
        for warning in self._warnings:
            LOGGER.warning(warning)

        if config.debug_dir is not None and config.debug_max_frames > 0:
            config.debug_dir.mkdir(parents=True, exist_ok=True)

    @property
    def references(self) -> dict[str, tuple[ReferenceEmbedding, ...]]:
        return self._references

    def set_references(
        self, references_by_target: Mapping[str, Sequence[ReferenceEmbedding]]
    ) -> dict[str, tuple[ReferenceEmbedding, ...]]:
        """Restore cached reference embeddings without running image inference."""
        if not references_by_target:
            raise ReferenceFaceError("At least one cached reference target is required")
        
        normalized: dict[str, list[ReferenceEmbedding]] = {}
        expected_size: int | None = None
        for target, references in references_by_target.items():
            if not references:
                raise ReferenceFaceError(f"At least one reference is required for target '{target}'")
            normalized[target] = []
            for reference in references:
                vector = np.asarray(reference.embedding, dtype=np.float32).reshape(-1)
                if vector.size == 0 or not np.all(np.isfinite(vector)):
                    raise ReferenceFaceError(f"Cached embedding for '{reference.source}' is empty/non-finite")
                if expected_size is None:
                    expected_size = int(vector.size)
                elif vector.size != expected_size:
                    raise ReferenceFaceError("Cached reference embeddings have inconsistent dimensions")
                norm = float(np.linalg.norm(vector))
                if not math.isfinite(norm) or norm <= 1e-12:
                    raise ReferenceFaceError(f"Cached embedding for '{reference.source}' has zero length")
                model_size = _model_embedding_size(self._recognizer)
                if model_size is not None and vector.size != model_size:
                    raise ReferenceFaceError(f"Cached embedding for '{reference.source}' has {vector.size} values")
                score = float(reference.detection_score)
                if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                    raise ReferenceFaceError(f"Cached detection score for '{reference.source}' is invalid")
                
                normalized[target].append(
                    ReferenceEmbedding(
                        source=Path(reference.source),
                        embedding=np.ascontiguousarray(vector / norm, dtype=np.float32),
                        face_box=reference.face_box,
                        detection_score=score,
                    )
                )

        with self._lock:
            self._references = {k: tuple(v) for k, v in normalized.items()}
            self._reference_matrices = {
                k: np.stack([ref.embedding for ref in v], axis=0).astype(np.float32, copy=False)
                for k, v in normalized.items()
            }
        return self._references

    def load_references(self, paths_by_target: Mapping[str, Sequence[str | Path]]) -> ReferenceLoadResult:
        """Detect and encode the largest face in every supplied reference."""
        if not paths_by_target:
            raise ReferenceFaceError("At least one reference target is required")

        accepted: dict[str, list[ReferenceEmbedding]] = {target: [] for target in paths_by_target}
        rejected: list[RejectedReference] = []
        warnings: list[str] = []

        with self._lock:
            for target, paths in paths_by_target.items():
                for supplied_path in paths:
                    path = Path(supplied_path).expanduser()
                    try:
                        image = _read_image_unicode(path, self._cv2)
                        detections = self._detect(image)
                        if not detections:
                            raise ReferenceFaceError("no face met the detection threshold")
                        if len(detections) > 1:
                            warning = f"Reference '{path}' contains {len(detections)} faces; using the largest face."
                            warnings.append(warning)
                            LOGGER.warning(warning)
                        bbox, landmarks, score = max(detections, key=lambda item: _box_from_array(item[0]).area)
                        box = _box_from_array(bbox)
                        if min(box.width, box.height) < self.config.min_face_pixels:
                            raise ReferenceFaceError(f"largest face is only {box.width:.0f}x{box.height:.0f} pixels")
                        embedding = self._embedding(image, bbox, landmarks, score)
                        accepted[target].append(
                            ReferenceEmbedding(
                                source=path,
                                embedding=embedding,
                                face_box=box,
                                detection_score=score,
                            )
                        )
                    except FaceModelError:
                        raise
                    except (OSError, ValueError, ReferenceFaceError) as exc:
                        reason = str(exc)
                        rejected.append(RejectedReference(path, reason))
                        warning = f"Rejected reference '{path}': {reason}"
                        warnings.append(warning)
                        LOGGER.warning(warning)
                    except Exception as exc:
                        reason = f"face processing failed: {exc}"
                        rejected.append(RejectedReference(path, reason))
                        warning = f"Rejected reference '{path}': {reason}"
                        warnings.append(warning)
                        LOGGER.warning(warning)

                if not accepted[target]:
                    detail = "; ".join(f"{item.source}: {item.reason}" for item in rejected if str(item.source) in map(str, paths))
                    raise ReferenceFaceError(f"None of the reference images for '{target}' contained a usable face ({detail})")

            self.set_references(accepted)
            for warning in warnings:
                if warning not in self._warnings:
                    self._warnings.append(warning)

        accepted_tuple = {k: tuple(v) for k, v in accepted.items()}
        return ReferenceLoadResult(accepted_tuple, tuple(rejected), tuple(warnings))

    def analyze_frame(
        self,
        frame_bgr: ImageBGR,
        timestamp_s: float,
        phase: str = "coarse",
    ) -> FrameAnalysis:
        """Analyze one BGR frame and compare every eligible face to all references."""

        if not math.isfinite(timestamp_s) or timestamp_s < 0.0:
            raise ValueError("timestamp_s must be a finite non-negative value")
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("frame_bgr must have shape (height, width, 3)")
        if frame_bgr.dtype != np.uint8:
            raise ValueError("frame_bgr must use uint8 BGR pixels")
        phase = phase.strip()
        if not phase:
            raise ValueError("phase must be a non-empty string")
        # Allow scanning with empty references (e.g. cleavage only)
        # if not self._reference_matrices:
        #     raise ReferenceFaceError("load_references() must be called before scanning")

        observations: list[FaceObservation] = []
        detection_seconds = 0.0
        recognition_seconds = 0.0
        with self._lock:
            detection_started = time.perf_counter()
            detected_faces = self._detect(frame_bgr)
            detection_seconds = time.perf_counter() - detection_started
            for bbox, landmarks, score in detected_faces:
                box = _box_from_array(bbox)
                eligible = min(box.width, box.height) >= self.config.min_face_pixels
                if not eligible:
                    observations.append(
                        FaceObservation(box, score, {}, {}, {}, False)
                    )
                    continue

                recognition_started = time.perf_counter()
                embedding = self._embedding(frame_bgr, bbox, landmarks, score)
                
                similarities = {}
                matches = {}
                best_indices = {}
                for target, matrix in self._reference_matrices.items():
                    sims = matrix @ embedding
                    best_idx = int(np.argmax(sims))
                    sim = float(np.clip(sims[best_idx], -1.0, 1.0))
                    similarities[target] = sim
                    matches[target] = sim >= self.config.recognition_threshold
                    best_indices[target] = best_idx

                recognition_seconds += time.perf_counter() - recognition_started
                observations.append(
                    FaceObservation(
                        box=box,
                        detection_score=score,
                        similarities=similarities,
                        matched_reference_indices=best_indices,
                        matches=matches,
                        eligible=True,
                    )
                )

            max_similarities = {}
            match_counts = {}
            targets_present = {}
            
            for target in self._reference_matrices.keys():
                target_sims = [item.similarities[target] for item in observations if target in item.similarities]
                max_similarities[target] = max(target_sims) if target_sims else None
                count = sum(item.matches.get(target, False) for item in observations)
                match_counts[target] = count
                targets_present[target] = count > 0

            debug_path: Path | None = None
            if self._should_save_debug(observations):
                try:
                    debug_path = self._save_debug_frame(
                        frame_bgr, timestamp_s, phase, observations
                    )
                except FaceEngineError as exc:
                    warning = f"Debug frame output was disabled: {exc}"
                    self._debug_disabled = True
                    if warning not in self._warnings:
                        self._warnings.append(warning)
                    LOGGER.warning(warning)

        return FrameAnalysis(
            timestamp_s=float(timestamp_s),
            phase=phase,
            faces=tuple(observations),
            targets_present=targets_present,
            max_similarities=max_similarities,
            match_counts=match_counts,
            debug_frame=debug_path,
            detection_seconds=detection_seconds,
            recognition_seconds=recognition_seconds,
        )

    def report(self) -> FaceEngineReport:
        """Return a serializable snapshot of models, providers, and thresholds."""

        return FaceEngineReport(
            models=self.model_paths,
            providers=self.providers,
            insightface_version=self._insightface_version,
            reference_count=len(self._references),
            debug_frames_saved=self._debug_frames_saved,
            detection_threshold=self.config.detection_threshold,
            recognition_threshold=self.config.recognition_threshold,
            min_face_pixels=self.config.min_face_pixels,
            warnings=tuple(self._warnings),
        )

    def _detect(
        self, image: ImageBGR
    ) -> list[tuple[NDArray[np.float32], NDArray[np.float32], float]]:
        try:
            bboxes, landmarks = self._detector.detect(
                image,
                input_size=self.config.detection_size,
                max_num=self.config.max_detected_faces,
            )
        except Exception as exc:
            raise FaceModelError(f"SCRFD inference failed: {exc}") from exc
        if bboxes is None or len(bboxes) == 0:
            return []
        if landmarks is None or len(landmarks) != len(bboxes):
            raise FaceModelError("SCRFD did not return five-point landmarks")

        found: list[tuple[NDArray[np.float32], NDArray[np.float32], float]] = []
        for bbox, keypoints in zip(bboxes, landmarks):
            score = float(bbox[4]) if len(bbox) > 4 else 1.0
            if score < self.config.detection_threshold:
                continue
            found.append(
                (
                    np.asarray(bbox[:4], dtype=np.float32),
                    np.asarray(keypoints, dtype=np.float32),
                    score,
                )
            )
        return found

    def _embedding(
        self,
        image: ImageBGR,
        bbox: NDArray[np.float32],
        landmarks: NDArray[np.float32],
        score: float,
    ) -> Embedding:
        face = self._face_type(bbox=bbox, kps=landmarks, det_score=score)
        try:
            raw = np.asarray(
                self._recognizer.get(image, face), dtype=np.float32
            ).reshape(-1)
        except Exception as exc:
            raise FaceModelError(f"ArcFace inference failed: {exc}") from exc
        norm = float(np.linalg.norm(raw))
        if not math.isfinite(norm) or norm <= 1e-12:
            raise FaceModelError("ArcFace returned an invalid zero-length embedding")
        return np.ascontiguousarray(raw / norm, dtype=np.float32)

    def _should_save_debug(self, observations: Sequence[FaceObservation]) -> bool:
        if self.config.debug_dir is None:
            return False
        if self._debug_disabled:
            return False
        if self._debug_frames_saved >= self.config.debug_max_frames:
            return False
        threshold = self.config.recognition_threshold
        margin = self.config.debug_similarity_margin
        return any(
            any(abs(sim - threshold) <= margin for sim in face.similarities.values())
            for face in observations
        )

    def _save_debug_frame(
        self,
        frame: ImageBGR,
        timestamp_s: float,
        phase: str,
        observations: Sequence[FaceObservation],
    ) -> Path:
        assert self.config.debug_dir is not None
        annotated = frame.copy()
        threshold = self.config.recognition_threshold
        margin = self.config.debug_similarity_margin
        for face in observations:
            left, top, right, bottom = (
                int(round(face.box.left)),
                int(round(face.box.top)),
                int(round(face.box.right)),
                int(round(face.box.bottom)),
            )
            
            any_near = False
            any_match = False
            best_sim_str = "n/a"
            if face.similarities:
                best_target = max(face.similarities, key=face.similarities.get)
                best_sim = face.similarities[best_target]
                any_near = abs(best_sim - threshold) <= margin
                any_match = face.matches.get(best_target, False)
                best_sim_str = f"{best_target[:3]}:{best_sim:.3f}"
                
            color = (
                (0, 165, 255)
                if any_near
                else ((0, 200, 0) if any_match else (80, 80, 220))
            )
            self._cv2.rectangle(annotated, (left, top), (right, bottom), color, 2)
            label = f"{best_sim_str} d{face.detection_score:.2f}"
            self._cv2.putText(
                annotated,
                label,
                (max(0, left), max(16, top - 6)),
                self._cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                1,
                self._cv2.LINE_AA,
            )
        self._cv2.putText(
            annotated,
            f"{_format_timestamp(timestamp_s)}  {phase}",
            (12, 25),
            self._cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            self._cv2.LINE_AA,
        )

        self._debug_frames_saved += 1
        safe_phase = "".join(
            character if character.isalnum() or character in "-_" else "_"
            for character in phase
        )[:32]
        timestamp_ms = int(round(timestamp_s * 1000.0))
        path = self.config.debug_dir / (
            f"match_{self._debug_frames_saved:04d}_{timestamp_ms:012d}_{safe_phase}.jpg"
        )
        ok, encoded = self._cv2.imencode(
            ".jpg", annotated, [self._cv2.IMWRITE_JPEG_QUALITY, 92]
        )
        if not ok:
            self._debug_frames_saved -= 1
            raise FaceEngineError(f"Could not encode debug image '{path}'")
        encoded_bytes = encoded.tobytes()
        for collision_index in range(1000):
            candidate = (
                path
                if collision_index == 0
                else path.with_name(
                    f"{path.stem}_{collision_index:03d}{path.suffix}"
                )
            )
            try:
                # Exclusive creation keeps an existing review frame intact when
                # a scan is repeated into the same debug directory.
                with candidate.open("xb") as stream:
                    stream.write(encoded_bytes)
                return candidate
            except FileExistsError:
                continue
            except OSError as exc:
                try:
                    candidate.unlink(missing_ok=True)
                except OSError:
                    pass
                self._debug_frames_saved -= 1
                raise FaceEngineError(
                    f"Could not write debug image '{candidate}': {exc}"
                ) from exc
        self._debug_frames_saved -= 1
        raise FaceEngineError(
            f"Could not choose a unique debug image name derived from '{path}'"
        )


def resolve_model_paths(config: FaceEngineConfig) -> FaceModelPaths:
    """Resolve Immich or standard InsightFace ``buffalo_l`` model layouts."""

    if config.detection_model is not None and config.recognition_model is not None:
        paths = FaceModelPaths(config.detection_model, config.recognition_model)
        _ensure_model_files(paths)
        return paths
    if (config.detection_model is None) != (config.recognition_model is None):
        raise FaceModelError(
            "detection_model and recognition_model must either both be set or both omitted"
        )

    root = config.model_root
    name = config.model_name
    bases: list[Path] = [root]
    if root.name.casefold() != name.casefold():
        bases.extend(
            [
                root / name,
                root / "models" / name,
                root / "facial-recognition" / name,
                root / "facial-recognition" / "models" / name,
            ]
        )

    unique_bases: list[Path] = []
    seen: set[str] = set()
    for base in bases:
        key = str(base.absolute()).casefold()
        if key not in seen:
            seen.add(key)
            unique_bases.append(base)

    for base in unique_bases:
        immich = FaceModelPaths(
            base / "detection" / "model.onnx",
            base / "recognition" / "model.onnx",
        )
        if immich.detection.is_file() and immich.recognition.is_file():
            return immich

        standard = FaceModelPaths(base / "det_10g.onnx", base / "w600k_r50.onnx")
        if standard.detection.is_file() and standard.recognition.is_file():
            return standard

    detection_candidates: list[Path] = []
    recognition_candidates: list[Path] = []
    if root.is_dir():
        for candidate in root.rglob("*.onnx"):
            stem = candidate.stem.casefold()
            parent = candidate.parent.name.casefold()
            if parent == "detection" or "scrfd" in stem or stem.startswith("det_"):
                detection_candidates.append(candidate)
            if (
                parent == "recognition"
                or "arcface" in stem
                or stem.startswith("w600k_")
            ):
                recognition_candidates.append(candidate)

    if len(detection_candidates) == 1 and len(recognition_candidates) == 1:
        return FaceModelPaths(detection_candidates[0], recognition_candidates[0])

    searched = ", ".join(str(base) for base in unique_bases)
    raise FaceModelError(
        "Could not uniquely locate local SCRFD and ArcFace ONNX files. "
        "Expected Immich '<root>/facial-recognition/buffalo_l/{detection,"
        "recognition}/model.onnx' or InsightFace "
        "'<root>/models/buffalo_l/{det_10g,w600k_r50}.onnx'. "
        f"Searched: {searched}"
    )


def _load_runtime_dependencies() -> tuple[Any, Any, str, Any, Any, Any]:
    try:
        import cv2  # type: ignore[import-not-found]
        import insightface  # type: ignore[import-not-found]
        import onnxruntime as ort  # type: ignore[import-not-found]
        from insightface.app.common import Face  # type: ignore[import-not-found]
        from insightface.model_zoo.arcface_onnx import (  # type: ignore[import-not-found]
            ArcFaceONNX,
        )
        from insightface.model_zoo.scrfd import SCRFD  # type: ignore[import-not-found]
    except ImportError as exc:
        raise FaceEngineDependencyError(
            "Face recognition requires opencv-python, onnxruntime (or "
            "onnxruntime-gpu), and insightface==0.7.3"
        ) from exc
    version = str(getattr(insightface, "__version__", "unknown"))
    return cv2, ort, version, Face, SCRFD, ArcFaceONNX


def _ensure_model_files(paths: FaceModelPaths) -> None:
    missing = [path for path in (paths.detection, paths.recognition) if not path.is_file()]
    if missing:
        raise FaceModelError(
            "Local model file(s) not found: " + ", ".join(str(path) for path in missing)
        )


def _choose_providers(
    available: tuple[str, ...], config: FaceEngineConfig
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    warnings: list[str] = []
    cpu = "CPUExecutionProvider"
    cuda = "CUDAExecutionProvider"
    tensorrt = "TensorrtExecutionProvider"
    if cpu not in available:
        raise FaceEngineDependencyError(
            f"ONNX Runtime does not expose {cpu}; available providers: {available}"
        )

    device = config.device
    if device == "cpu":
        return (cpu,), ()
    if device == "auto":
        if cuda in available:
            return (cuda, cpu), ()
        if tensorrt in available:
            return (tensorrt, cpu), ()
        warning = "No ONNX Runtime GPU provider is available; inference will use CPU."
        return (cpu,), (warning,)
    if device == "cuda":
        if cuda in available:
            return (cuda, cpu), ()
        if not config.allow_cpu_fallback:
            raise FaceEngineDependencyError(
                f"CUDAExecutionProvider was requested but is unavailable: {available}"
            )
        warning = "CUDA was requested but unavailable; explicitly falling back to CPU."
        return (cpu,), (warning,)

    if tensorrt in available:
        order = [tensorrt]
        if cuda in available:
            order.append(cuda)
        order.append(cpu)
        return tuple(order), ()
    if not config.allow_cpu_fallback:
        raise FaceEngineDependencyError(
            f"TensorrtExecutionProvider was requested but is unavailable: {available}"
        )
    if cuda in available:
        warning = "TensorRT was requested but unavailable; explicitly falling back to CUDA."
        return (cuda, cpu), (warning,)
    warning = "TensorRT was requested but unavailable; explicitly falling back to CPU."
    return (cpu,), (warning,)


def _verify_provider_selection(
    *,
    config: FaceEngineConfig,
    available: tuple[str, ...],
    requested: tuple[str, ...],
    detector_active: tuple[str, ...],
    recognizer_active: tuple[str, ...],
    initial_warnings: tuple[str, ...],
) -> ProviderSelection:
    warnings = list(initial_warnings)
    common = [
        provider
        for provider in requested
        if provider in detector_active and provider in recognizer_active
    ]
    if not common:
        raise FaceModelError(
            "The SCRFD and ArcFace sessions have no requested provider in common. "
            f"Detector={detector_active}; recognizer={recognizer_active}"
        )
    selected = common[0]
    gpu_active = selected in {"CUDAExecutionProvider", "TensorrtExecutionProvider"}
    wanted_gpu = config.device in {"auto", "cuda", "tensorrt"}
    fallback_used = wanted_gpu and not gpu_active
    if fallback_used:
        warning = (
            "Both ONNX model sessions selected CPUExecutionProvider; GPU inference "
            "is not active."
        )
        if warning not in warnings:
            warnings.append(warning)
        if not config.allow_cpu_fallback and config.device != "auto":
            raise FaceModelError(warning)

    if selected != requested[0]:
        warning = (
            f"Requested primary provider {requested[0]} was not active for both models; "
            f"using {selected}."
        )
        if not config.allow_cpu_fallback and config.device != "auto":
            raise FaceModelError(warning)
        if warning not in warnings:
            warnings.append(warning)
        fallback_used = True
    return ProviderSelection(
        requested_device=config.device,
        available=available,
        requested_order=requested,
        detector_active=detector_active,
        recognizer_active=recognizer_active,
        selected=selected,
        gpu_active=gpu_active,
        fallback_used=fallback_used,
        warnings=tuple(warnings),
    )


def _verify_model_task(model: Any, expected: str, path: Path) -> None:
    task = str(getattr(model, "taskname", "")).casefold()
    if task != expected:
        raise FaceModelError(
            f"'{path}' loaded as task '{task or 'unknown'}', expected '{expected}'"
        )
    class_name = type(model).__name__.casefold()
    if expected == "detection" and "scrfd" not in class_name:
        raise FaceModelError(
            f"Detection model '{path}' is {type(model).__name__}, not SCRFD"
        )
    if expected == "recognition" and not (
        "arcface" in class_name or "arcfaceonnx" in class_name
    ):
        raise FaceModelError(
            f"Recognition model '{path}' is {type(model).__name__}, not ArcFace"
        )


def _session_providers(model: Any) -> tuple[str, ...]:
    session = getattr(model, "session", None)
    get_providers = getattr(session, "get_providers", None)
    if not callable(get_providers):
        raise FaceModelError("InsightFace model does not expose its ONNX Runtime session")
    return tuple(str(provider) for provider in get_providers())


def _model_embedding_size(model: Any) -> int | None:
    output_shape = getattr(model, "output_shape", None)
    if not isinstance(output_shape, (list, tuple)) or not output_shape:
        return None
    size = output_shape[-1]
    return int(size) if isinstance(size, int) and size > 0 else None


def _read_image_unicode(path: Path, cv2: Any) -> ImageBGR:
    if not path.is_file():
        raise ReferenceFaceError("file does not exist")
    try:
        encoded = np.fromfile(str(path), dtype=np.uint8)
    except OSError as exc:
        raise ReferenceFaceError(f"could not read file: {exc}") from exc
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ReferenceFaceError("file is not a supported image")
    return np.asarray(image, dtype=np.uint8)


def _box_from_array(bbox: NDArray[np.float32]) -> FaceBox:
    return FaceBox(*(float(value) for value in bbox[:4]))


def _format_timestamp(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000.0)))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


__all__ = [
    "Embedding",
    "FaceBox",
    "FaceEngine",
    "FaceEngineConfig",
    "FaceEngineDependencyError",
    "FaceEngineError",
    "FaceEngineReport",
    "FaceModelError",
    "FaceModelPaths",
    "FaceObservation",
    "FrameAnalysis",
    "ImageBGR",
    "ProviderSelection",
    "ReferenceEmbedding",
    "ReferenceFaceError",
    "ReferenceLoadResult",
    "RejectedReference",
    "resolve_model_paths",
]
