"""Adaptive coarse-to-fine face-recognition scan orchestration."""

from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass, replace
import hashlib
from importlib import metadata as importlib_metadata
import logging
from dataclasses import replace
from dataclasses import replace
import math
import os
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

import cv2
import numpy as np

from .cache import (
    CacheStore,
    atomic_write_json,
    fingerprint_references,
    fingerprint_video,
    read_json,
    scan_identity,
    write_scan_result,
)
from .face_engine import (
    FaceBox,
    FaceEngine,
    FaceEngineConfig,
    FaceEngineError,
    ReferenceEmbedding,
    resolve_model_paths,
)
from .cleavage import (
    CleavageConfig,
    CleavageDetector,
    CleavageHead,
    ClipEmbedder,
)
from .temporal import (
    DEFAULT_CLEAVAGE_THRESHOLD,
    build_intervals,
    candidate_refinement_windows,
    rebuild_scan_result,
    _evaluate_logic,
)
from .types import Observation, ScanResult, TimeWindow
from .video import FFmpegVideoSampler, VideoError, VideoSamplerConfig, probe_video


class ScanRunError(RuntimeError):
    """Raised for a user-actionable scan failure."""


RECOGNITION_ALGORITHM_VERSION = 3


def _path_token(path: Path) -> str:
    return str(path.expanduser().resolve(strict=False)).replace("\\", "/").casefold()


def _path_is_at_or_below(path: Path, possible_file: Path) -> bool:
    child = _path_token(path).rstrip("/")
    parent = _path_token(possible_file).rstrip("/")
    return child == parent or child.startswith(parent + "/")


def _nearest_existing_parent(path: Path) -> Path:
    candidate = path.expanduser().resolve(strict=False).parent
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    return candidate


@dataclass(frozen=True, slots=True)
class ScanOptions:
    """Inputs and the intentionally small set of scan tuning controls."""

    video: Path
    targets: dict[str, tuple[Path, ...]]
    matches_json: Path
    cache_dir: Path
    model_root: Path
    logic: str | None = None
    scan_fps: float = 2.0
    refine_fps: float = 10.0
    threshold: float = 0.45
    pre_padding: float = 1.0
    post_padding: float = 1.0
    merge_gap: float = 2.0
    miss_timeout: float = 1.5
    device: str = "auto"
    hardware_decode: str = "none"
    min_face_pixels: int = 40
    debug_dir: Path | None = None
    force_rescan: bool = False
    max_size: int | None = None
    require_cleavage: bool = False
    # Applied when intervals are built, not during inference: sweeping it
    # re-derives ranges from the cached scan instead of re-running detection.
    cleavage_threshold: float = DEFAULT_CLEAVAGE_THRESHOLD
    cleavage_head: Path | None = None
    cleavage_clip_model: Path | None = None
    cleavage_proposal_model: str = "640m"
    cleavage_proposal_path: Path | None = None
    cleavage_require_face: bool = False
    cleavage_dedupe: bool = True
    cleavage_use_llm: bool = False
    cleavage_llm_endpoint: str = "http://host.docker.internal:1234/v1/chat/completions"

    def __post_init__(self) -> None:
        object.__setattr__(self, "video", Path(self.video))
        object.__setattr__(self, "targets", {k: tuple(Path(p) for p in v) for k, v in self.targets.items()})
        object.__setattr__(self, "matches_json", Path(self.matches_json))
        object.__setattr__(self, "cache_dir", Path(self.cache_dir))
        object.__setattr__(self, "model_root", Path(self.model_root))
        if self.debug_dir is not None:
            object.__setattr__(self, "debug_dir", Path(self.debug_dir))
        if not self.targets and not self.require_cleavage:
            raise ValueError("at least one target or require_cleavage is required")
        for target, paths in self.targets.items():
            if not target.strip():
                raise ValueError("target label cannot be empty")
            if not paths:
                raise ValueError(f"at least one reference image is required for target '{target}'")
        for name in ("scan_fps", "refine_fps"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and greater than zero")
        if not -1.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must be between -1 and 1")
        for name in ("pre_padding", "post_padding", "merge_gap", "miss_timeout"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.device not in {"auto", "cuda", "cpu"}:
            raise ValueError("device must be auto, cuda, or cpu")
        if self.hardware_decode not in {"none", "auto", "cuda"}:
            raise ValueError("hardware_decode must be none, auto, or cuda")
        if not isinstance(self.min_face_pixels, int) or self.min_face_pixels < 1:
            raise ValueError("min_face_pixels must be a positive integer")
        if not 0.0 <= float(self.cleavage_threshold) <= 1.0:
            raise ValueError("cleavage_threshold must be between 0 and 1")
        if self.cleavage_proposal_model not in {"320n", "640m"}:
            raise ValueError("cleavage_proposal_model must be 320n or 640m")
        if self.cleavage_head is not None:
            object.__setattr__(self, "cleavage_head", Path(self.cleavage_head))
        if self.cleavage_clip_model is not None:
            object.__setattr__(self, "cleavage_clip_model", Path(self.cleavage_clip_model))
        if self.cleavage_proposal_path is not None:
            object.__setattr__(self, "cleavage_proposal_path", Path(self.cleavage_proposal_path))

    def cleavage_config(self) -> CleavageConfig:
        return CleavageConfig(
            device=self.device,
            proposal_model=self.cleavage_proposal_model,
            clip_model_path=str(self.cleavage_clip_model) if self.cleavage_clip_model else None,
            head_path=str(self.cleavage_head) if self.cleavage_head else None,
            require_face=self.cleavage_require_face,
            dedupe_enabled=self.cleavage_dedupe,
            threshold=float(self.cleavage_threshold),
        )


class _GpuMonitor:
    """Low-overhead utilization sampling; absence never breaks a scan."""

    def __init__(self, enabled: bool) -> None:
        self._enabled = enabled and shutil.which("nvidia-smi") is not None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[tuple[float, float, float]] = []

    def start(self) -> None:
        if not self._enabled:
            return
        self._thread = threading.Thread(target=self._run, name="gpu-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> Mapping[str, float | int | bool]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if not self._samples:
            return {"observable": False, "sample_count": 0}
        gpu = [sample[0] for sample in self._samples]
        memory = [sample[1] for sample in self._samples]
        power = [sample[2] for sample in self._samples]
        return {
            "observable": True,
            "sample_count": len(self._samples),
            "average_gpu_utilization_percent": round(math.fsum(gpu) / len(gpu), 2),
            "maximum_gpu_utilization_percent": max(gpu),
            "maximum_memory_used_mib": max(memory),
            "average_power_watts": round(math.fsum(power) / len(power), 2),
        }

    def _run(self) -> None:
        command = [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.used,power.draw",
            "--format=csv,noheader,nounits",
            "--id=0",
        ]
        while not self._stop.is_set():
            try:
                completed = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=5.0,
                )
                line = completed.stdout.splitlines()[0] if completed.stdout else ""
                values = [float(item.strip()) for item in line.split(",")]
                if completed.returncode == 0 and len(values) == 3:
                    self._samples.append((values[0], values[1], values[2]))
            except (OSError, ValueError, subprocess.SubprocessError):
                self._enabled = False
                return
            self._stop.wait(2.0)


class _ProgressReporter:
    def __init__(self, logger: logging.Logger, duration: float | None, label: str) -> None:
        self.logger = logger
        self.duration = duration
        self.label = label
        self.started = time.perf_counter()
        self.last_log = self.started
        self.frames = 0

    def frame(self, timestamp: float) -> None:
        self.frames += 1
        now = time.perf_counter()
        if now - self.last_log < 5.0:
            return
        elapsed = max(now - self.started, 1e-9)
        rate = self.frames / elapsed
        realtime = timestamp / elapsed if timestamp >= 0 else 0.0
        if self.duration and self.duration > 0:
            percent = min(100.0, max(0.0, timestamp / self.duration * 100.0))
            self.logger.info(
                "%s: %5.1f%% | video %s | %.1f analyzed fps | %.1fx realtime",
                self.label,
                percent,
                _format_duration(timestamp),
                rate,
                realtime,
            )
        else:
            self.logger.info(
                "%s: video %s | %.1f analyzed fps", self.label, _format_duration(timestamp), rate
            )
        self.last_log = now


def _format_duration(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds):
        return "unknown"
    whole = max(0, int(round(seconds)))
    hours, remainder = divmod(whole, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _model_signature(config: FaceEngineConfig) -> tuple[dict[str, Any], str]:
    paths = resolve_model_paths(config)
    signature = {
        "name": config.model_name,
        "detection": fingerprint_video(paths.detection),
        "recognition": fingerprint_video(paths.recognition),
    }
    return signature, f"{config.model_name}:SCRFD+ArcFace"


def _settings(options: ScanOptions, model_signature: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "algorithm_version": RECOGNITION_ALGORITHM_VERSION,
        "recognition_code_sha256": _recognition_code_signature(),
        "runtime_versions": _runtime_versions(),
        "logic": options.logic,
        "scan_fps": float(options.scan_fps),
        "refine_fps": float(options.refine_fps),
        "threshold": float(options.threshold),
        "miss_timeout": float(options.miss_timeout),
        "pre_padding": float(options.pre_padding),
        "post_padding": float(options.post_padding),
        "merge_gap": float(options.merge_gap),
        "device": options.device,
        "hardware_decode": options.hardware_decode,
        "require_cleavage": getattr(options, "require_cleavage", False),
        # Recognition-affecting cleavage configuration. The accept threshold is
        # intentionally absent: it belongs to interval construction.
        "cleavage": (
            options.cleavage_config().identity_settings()
            if getattr(options, "require_cleavage", False)
            else None
        ),
        "cleavage_threshold": float(getattr(options, "cleavage_threshold", DEFAULT_CLEAVAGE_THRESHOLD)),
        "detection_size": [640, 640],
        "detection_threshold": 0.5,
        "minimum_face_pixels": options.min_face_pixels,
        "model_signature": dict(model_signature),
    }


def _recognition_code_signature() -> str:
    """Invalidate observations when recognition/refinement code changes."""

    digest = hashlib.sha256()
    package = Path(__file__).resolve().parent
    for name in (
        "cache.py",
        "cleavage.py",
        "proposals.py",
        "face_engine.py",
        "scanner.py",
        "temporal.py",
        "types.py",
        "video.py",
    ):
        path = package / name
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def _runtime_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for distribution in (
        "insightface",
        "onnxruntime-gpu",
        "onnxruntime",
        "opencv-python-headless",
        "opencv-python",
        "numpy",
    ):
        try:
            versions[distribution] = importlib_metadata.version(distribution)
        except importlib_metadata.PackageNotFoundError:
            continue
    ffmpeg_path = os.environ.get("PVE_FFMPEG", "ffmpeg")
    try:
        completed = subprocess.run(
            [ffmpeg_path, "-version"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10.0,
        )
        first_line = completed.stdout.splitlines()[0].strip() if completed.stdout else ""
        versions["ffmpeg"] = first_line or "unavailable"
    except (OSError, subprocess.SubprocessError):
        versions["ffmpeg"] = "unavailable"
    return versions


def _observation_from_analysis(analysis: Any) -> tuple[Observation, int]:
    bbox = None
    detection_score = None
    
    global_max_sim = -1.0
    for target, max_sim in analysis.max_similarities.items():
        if max_sim is not None and max_sim > global_max_sim:
            global_max_sim = max_sim
            best_face = analysis.best_faces.get(target)
            if best_face:
                bbox = (best_face.box.left, best_face.box.top, best_face.box.right, best_face.box.bottom)
                detection_score = float(best_face.detection_score)

    return (
        Observation(
            timestamp=float(analysis.timestamp_s),
            matches=dict(analysis.targets_present),
            similarities={k: float(v) for k, v in analysis.max_similarities.items() if v is not None},
            best_bbox=bbox,
            best_detection_score=detection_score,
            phase=str(analysis.phase),
        ),
        len(analysis.faces),
    )


def _inside(timestamp: float, windows: Sequence[TimeWindow]) -> bool:
    return any(window.start <= timestamp <= window.end for window in windows)


def _deduplicate(observations: Iterable[Observation]) -> tuple[Observation, ...]:
    """Prefer refined evidence when nominal FFmpeg timestamps coincide."""

    chosen: dict[int, Observation] = {}
    for item in sorted(observations, key=lambda observation: observation.timestamp):
        key = int(round(item.timestamp * 1_000_000))
        previous = chosen.get(key)
        if previous is None or (previous.phase != "refined" and item.phase == "refined"):
            chosen[key] = item
    return tuple(sorted(chosen.values(), key=lambda observation: observation.timestamp))


def _reference_arrays(
    result: Any, supplied_paths: Mapping[str, Sequence[Path]]
) -> dict[str, Any]:
    arrays = {}
    for target, paths in supplied_paths.items():
        normalised_supplied = [str(path.resolve()) for path in paths]
        source_indices: list[int] = []
        target_refs = result.references.get(target, ())
        for reference in target_refs:
            try:
                source_indices.append(normalised_supplied.index(str(reference.source.resolve())))
            except ValueError as exc:
                raise ScanRunError(f"accepted reference is not in the supplied path list for '{target}': {reference.source}") from exc
        
        arrays[f"{target}_embeddings"] = np.stack([ref.embedding for ref in target_refs]) if target_refs else np.zeros((0,0), dtype=np.float32)
        arrays[f"{target}_boxes"] = np.asarray([ref.face_box.as_list() for ref in target_refs]) if target_refs else np.zeros((0,4), dtype=np.float32)
        arrays[f"{target}_detection_scores"] = np.asarray([ref.detection_score for ref in target_refs], dtype=np.float32) if target_refs else np.zeros((0,), dtype=np.float32)
        arrays[f"{target}_source_indices"] = np.asarray(source_indices, dtype=np.int32)
    return arrays


def _restore_references(
    engine: FaceEngine,
    arrays: Mapping[str, np.ndarray[Any, Any]],
    paths: Mapping[str, Sequence[Path]],
) -> bool:
    try:
        references = {}
        for target, target_paths in paths.items():
            embeddings = np.asarray(arrays[f"{target}_embeddings"], dtype=np.float32)
            boxes = np.asarray(arrays[f"{target}_boxes"], dtype=np.float32)
            scores = np.asarray(arrays[f"{target}_detection_scores"], dtype=np.float32)
            indices = np.asarray(
                arrays.get(f"{target}_source_indices", np.arange(len(target_paths))), dtype=np.int32
            ).reshape(-1)
            accepted_count = embeddings.shape[0]
            if (
                accepted_count < 1
                or boxes.shape != (accepted_count, 4)
                or scores.shape[0] != accepted_count
                or indices.shape[0] != accepted_count
                or any(index < 0 or index >= len(target_paths) for index in indices)
            ):
                return False
            references[target] = tuple(
                ReferenceEmbedding(
                    source=target_paths[int(indices[index])],
                    embedding=embeddings[index],
                    face_box=FaceBox(*[float(value) for value in boxes[index]]),
                    detection_score=float(scores[index]),
                )
                for index in range(accepted_count)
            )
        engine.set_references(references)
        return True
    except (KeyError, TypeError, ValueError, IndexError, FaceEngineError):
        return False


def _read_observation_checkpoint(
    path: Path, identity: str
) -> tuple[tuple[Observation, ...], Mapping[str, Any]] | None:
    if not path.is_file():
        return None
    try:
        payload = read_json(path)
        if not isinstance(payload, Mapping):
            return None
        if payload.get("scan_identity") != identity:
            return None
        for state_field in ("complete", "forced_pass"):
            if state_field in payload and not isinstance(payload[state_field], bool):
                return None
        observations = tuple(
            Observation.from_dict(item) for item in payload["observations"]
        )
        return observations, payload
    except (OSError, TypeError, ValueError, KeyError, AttributeError):
        return None


def _write_observation_checkpoint(
    path: Path, identity: str, observations: Sequence[Observation], **extra: Any
) -> None:
    atomic_write_json(
        path,
        {
            "scan_identity": identity,
            "observations": [item.to_dict() for item in observations],
            **extra,
        },
    )


def _has_active_checkpoint(
    final_result: Path, checkpoints: Sequence[Path], identity: str
) -> bool:
    valid: list[tuple[Path, Mapping[str, Any]]] = []
    for path in checkpoints:
        restored = _read_observation_checkpoint(path, identity)
        if restored is None:
            continue
        _, payload = restored
        complete = payload.get("complete", True)
        forced = payload.get("forced_pass", False)
        if not isinstance(complete, bool) or not isinstance(forced, bool):
            continue
        valid.append((path, payload))
    if not valid:
        return False
    if not final_result.is_file():
        return True
    try:
        final_mtime = final_result.stat().st_mtime_ns
        for path, payload in valid:
            incomplete = payload.get("complete", True) is False
            forced_pass = payload.get("forced_pass", False) is True
            # A forced marker is explicit pass state and remains authoritative
            # even if a clock adjustment makes its mtime look older. Completed
            # scans settle every marker back to forced_pass=False.
            if forced_pass:
                return True
            checkpoint_mtime = path.stat().st_mtime_ns
            if incomplete and checkpoint_mtime >= final_mtime:
                return True
        return False
    except OSError:
        return True


def _completed_window_count(payload: Mapping[str, Any], window_count: int) -> int:
    value = payload.get("completed_windows", 0)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("completed_windows must be an integer")
    if value < 0 or value > window_count:
        raise ValueError(
            f"completed_windows must be between 0 and {window_count}"
        )
    return value


class FastNudeDetector:
    """High-throughput NudeNet detector using 640m.onnx (YOLOv8 medium, 640x640).

    Uses CUDA when available for GPU-accelerated inference, with CPU fallback.
    Downloads the higher-accuracy 640m model from HuggingFace on first use.
    """

    def __init__(
        self,
        model_path: str | None = None,
        target_size: int = 640,
        workers: int = 4,
        device: str = "auto",
        prefer_model: str = "640m",
    ) -> None:
        import onnxruntime as ort

        self.target_size = target_size
        if model_path is None:
            if prefer_model == "320n":
                # Bundled with the nudenet package; no download, ~4x cheaper
                # than 640m. Adequate here because this stage only localises a
                # chest -- the second stage makes the actual judgement.
                import nudenet

                model_path = os.path.join(os.path.dirname(nudenet.__file__), "320n.onnx")
                self.target_size = 320
            else:
                try:
                    from huggingface_hub import hf_hub_download
                    try:
                        # Try cached/offline first to avoid network retries in Docker
                        model_path = hf_hub_download(
                            "zhangsongbo365/nudenet_onnx", "640m.onnx",
                            local_files_only=True,
                        )
                    except Exception:
                        model_path = hf_hub_download(
                            "zhangsongbo365/nudenet_onnx", "640m.onnx",
                        )
                except Exception:
                    import nudenet
                    model_path = os.path.join(os.path.dirname(nudenet.__file__), "320n.onnx")
                    self.target_size = 320

        # Select providers: prefer CUDA for GPU inference
        providers = ["CPUExecutionProvider"]
        if device != "cpu":
            available = ort.get_available_providers()
            if "CUDAExecutionProvider" in available:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        self.workers = max(1, min(workers, os.cpu_count() or 4))
        self.sessions = []
        cpu_threads = max(1, min(4, (os.cpu_count() or 4) // self.workers))
        num_sessions = 1 if "CUDAExecutionProvider" in providers else self.workers
        for _ in range(num_sessions):
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = cpu_threads
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
            self.sessions.append(sess)
        self.input_name = self.sessions[0].get_inputs()[0].name
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=self.workers)
        active_provider = self.sessions[0].get_providers()[0]
        logging.getLogger(__name__).info(
            "FastNudeDetector active: %d session(s) on %s, model=%s, resolution=%d",
            num_sessions,
            active_provider,
            os.path.basename(model_path),
            self.target_size,
        )

    def detect(self, image_bgr: np.ndarray) -> list[dict[str, Any]]:
        from nudenet.nudenet import _read_image, _postprocess
        blob, x_ratio, y_ratio, x_pad, y_pad, orig_w, orig_h = _read_image(image_bgr, self.target_size)
        outputs = self.sessions[0].run(None, {self.input_name: blob})
        return _postprocess(
            outputs,
            x_pad,
            y_pad,
            x_ratio,
            y_ratio,
            orig_w,
            orig_h,
            self.target_size,
            self.target_size,
        )

    def detect_batch(self, images: Sequence[np.ndarray]) -> list[list[dict[str, Any]]]:
        if not images:
            return []
        if len(images) == 1:
            return [self.detect(images[0])]

        from nudenet.nudenet import _read_image, _postprocess

        def _worker(item: tuple[int, np.ndarray]) -> tuple[int, list[dict[str, Any]]]:
            idx, img = item
            sess = self.sessions[idx % len(self.sessions)]
            blob, x_ratio, y_ratio, x_pad, y_pad, orig_w, orig_h = _read_image(img, self.target_size)
            outputs = sess.run(None, {self.input_name: blob})
            det = _postprocess(
                outputs,
                x_pad,
                y_pad,
                x_ratio,
                y_ratio,
                orig_w,
                orig_h,
                self.target_size,
                self.target_size,
            )
            return idx, det

        results = list(self._pool.map(_worker, enumerate(images)))
        results.sort(key=lambda x: x[0])
        return [r[1] for r in results]


def _scan_segment(
    engine: FaceEngine,
    video: Path,
    *,
    fps: float,
    phase: str,
    hardware_decode: str,
    start: float = 0.0,
    end: float | None = None,
    video_info: Any,
    progress: _ProgressReporter | None,
    checkpoint_callback: Callable[[Sequence[Observation], int, float], None]
    | None = None,
    checkpoint_every: int = 250,
    max_size: int | None = None,
    cleavage_detector: CleavageDetector | None = None,
    cleavage_threshold: float = DEFAULT_CLEAVAGE_THRESHOLD,
    skip_face_analysis: bool = False,
) -> tuple[list[Observation], int, float, float, float, int]:
    config = VideoSamplerConfig(
        fps=fps,
        ffmpeg_path=os.environ.get("PVE_FFMPEG", "ffmpeg"),
        ffprobe_path=os.environ.get("PVE_FFPROBE", "ffprobe"),
        hardware_acceleration=hardware_decode,
        max_size=max_size,
    )
    sampler = FFmpegVideoSampler(video, config, video_info=video_info)
    observations: list[Observation] = []
    faces_detected = 0
    inference_seconds = 0.0
    detection_seconds = 0.0
    recognition_seconds = 0.0
    recognized_faces = 0
    try:
        def _iter_frames_async(sampler, start_s, end_s, max_queue_size=20):
            q = queue.Queue(maxsize=max_queue_size)
            error = None

            def worker():
                nonlocal error
                try:
                    for frame in sampler.iter_frames(start_s=start_s, end_s=end_s):
                        q.put(frame)
                except Exception as e:
                    error = e
                finally:
                    q.put(None)

            t = threading.Thread(target=worker, daemon=True)
            t.start()

            while True:
                frame = q.get()
                if frame is None:
                    if error is not None:
                        raise error
                    break
                yield frame

        # One buffer serves both stages. Cleavage scoring is materially faster
        # when the proposal model and CLIP see full batches, and face
        # recognition is unaffected by buffering.
        batch_size = 8 if cleavage_detector is not None else 1
        frame_buffer = []

        def _flush_buffer():
            nonlocal inference_seconds, detection_seconds, recognition_seconds
            nonlocal recognized_faces, faces_detected
            if not frame_buffer:
                return

            batch_observations: list[Observation] = []
            for frame in frame_buffer:
                if skip_face_analysis:
                    batch_observations.append(
                        Observation(
                            timestamp=float(frame.timestamp_s),
                            matches={},
                            similarities={},
                            best_bbox=None,
                            best_detection_score=None,
                            phase=phase,
                        )
                    )
                    continue
                before = time.perf_counter()
                analysis = engine.analyze_frame(
                    frame.image_bgr, frame.timestamp_s, phase=phase
                )
                observation, face_count = _observation_from_analysis(analysis)
                inference_seconds += time.perf_counter() - before
                detection_seconds += float(getattr(analysis, "detection_seconds", 0.0))
                recognition_seconds += float(
                    getattr(analysis, "recognition_seconds", 0.0)
                )
                recognized_faces += sum(
                    bool(getattr(face, "eligible", False)) for face in analysis.faces
                )
                faces_detected += face_count
                batch_observations.append(observation)

            if cleavage_detector is not None:
                before = time.perf_counter()
                scores = cleavage_detector.score_frames(
                    [frame.image_bgr for frame in frame_buffer]
                )
                inference_seconds += time.perf_counter() - before
                # The boolean is derived here only so v2 readers still work;
                # `cleavage_score` is the value intervals are actually built
                # from, and it is stored unthresholded.
                batch_observations = [
                    replace(
                        observation,
                        cleavage_score=float(score.score),
                        cleavage=float(score.score) >= cleavage_threshold,
                        cleavage_prominence=score.prominence,
                    )
                    for observation, score in zip(batch_observations, scores)
                ]

            for frame, observation in zip(frame_buffer, batch_observations):
                observations.append(observation)
                if progress is not None:
                    progress.frame(frame.timestamp_s)
                if (
                    checkpoint_callback is not None
                    and len(observations) % checkpoint_every == 0
                ):
                    checkpoint_callback(observations, faces_detected, inference_seconds)
            frame_buffer.clear()

        for frame in _iter_frames_async(sampler, start_s=start, end_s=end):
            frame_buffer.append(frame)
            if len(frame_buffer) >= batch_size:
                _flush_buffer()
        _flush_buffer()
    except (KeyboardInterrupt, FaceEngineError, VideoError):
        if checkpoint_callback is not None and observations:
            checkpoint_callback(observations, faces_detected, inference_seconds)
        sampler.cancel()
        raise
    return (
        observations,
        faces_detected,
        inference_seconds,
        detection_seconds,
        recognition_seconds,
        recognized_faces,
    )


def _video_duration(video_info: Any) -> float | None:
    duration = video_info.duration_s
    if duration is None:
        duration = video_info.video.duration_s
    return None if duration is None else float(duration)


def scan_video(options: ScanOptions, *, logger: logging.Logger | None = None) -> ScanResult:
    """Run or reuse recognition, rebuild temporal intervals, and persist JSON."""

    log = logger or logging.getLogger(__name__)
    matches_token = _path_token(options.matches_json)
    protected_inputs = [options.video]
    for paths in options.targets.values():
        protected_inputs.extend(paths)
        
    for protected in protected_inputs:
        if matches_token == _path_token(protected):
            raise ScanRunError(
                f"matches JSON must not overwrite an input file: {protected}"
            )
    if options.matches_json.suffix.casefold() != ".json":
        raise ScanRunError("--matches-json must use a .json extension")
    if options.matches_json.exists() and options.matches_json.is_dir():
        raise ScanRunError(f"matches JSON path is a directory: {options.matches_json}")
    existing_parent = _nearest_existing_parent(options.matches_json)
    if not existing_parent.is_dir():
        raise ScanRunError(
            f"matches JSON parent path is not a directory: {existing_parent}"
        )
    if options.cache_dir.exists() and not options.cache_dir.is_dir():
        raise ScanRunError(f"cache path exists and is not a directory: {options.cache_dir}")
    if _path_token(options.cache_dir) == matches_token:
        raise ScanRunError("cache directory and matches JSON must be different paths")
    if options.debug_dir is not None:
        if options.debug_dir.exists() and not options.debug_dir.is_dir():
            raise ScanRunError(
                f"debug path exists and is not a directory: {options.debug_dir}"
            )
        if _path_token(options.debug_dir) in {
            matches_token,
            _path_token(options.cache_dir),
        }:
            raise ScanRunError(
                "debug directory must differ from matches JSON and cache directory"
            )
    directory_paths = [options.cache_dir]
    if options.debug_dir is not None:
        directory_paths.append(options.debug_dir)
    protected_files = [options.matches_json, *protected_inputs]
    for directory in directory_paths:
        for protected in protected_files:
            if _path_is_at_or_below(directory, protected):
                raise ScanRunError(
                    f"directory path must not be nested beneath an input/output file: {directory}"
                )
    if not options.video.is_file():
        raise ScanRunError(f"video does not exist or is not a file: {options.video}")
    missing_references = [path for paths in options.targets.values() for path in paths if not path.is_file()]
    if missing_references:
        raise ScanRunError(f"reference image does not exist: {missing_references[0]}")

    try:
        video_info = probe_video(
            options.video, os.environ.get("PVE_FFPROBE", "ffprobe")
        )
        duration = _video_duration(video_info)
        engine_config = FaceEngineConfig(
            model_root=options.model_root,
            device=options.device,  # type: ignore[arg-type]
            recognition_threshold=options.threshold,
            min_face_pixels=options.min_face_pixels,
            allow_cpu_fallback=options.device == "auto",
            debug_dir=options.debug_dir,
        )
        model_signature, model_label = _model_signature(engine_config)
        settings = _settings(options, model_signature)
        video_fingerprint = fingerprint_video(options.video)
        reference_fingerprints = {target: fingerprint_references(paths) for target, paths in options.targets.items()}
        identity = scan_identity(
            video_fingerprint,
            reference_fingerprints,
            settings,
            model=model_label,
        )
    except (OSError, ValueError, RuntimeError, FaceEngineError, VideoError) as exc:
        raise ScanRunError(str(exc)) from exc

    log.info(
        "Video: %s | %dx%d | duration %s | coarse %.2f fps (~%s frames)",
        options.video,
        video_info.video.width,
        video_info.video.height,
        _format_duration(duration),
        options.scan_fps,
        "unknown" if duration is None else f"{math.ceil(duration * options.scan_fps):,}",
    )

    cache = CacheStore(options.cache_dir)
    coarse_checkpoint = cache.directory(identity) / "coarse.json"
    refined_checkpoint = cache.directory(identity) / "refined.json"
    final_cache_path = cache.result_path(identity)
    active_checkpoint = _has_active_checkpoint(
        final_cache_path, (coarse_checkpoint, refined_checkpoint), identity
    )
    checkpoint_forced_pass = bool(options.force_rescan)
    if active_checkpoint and not checkpoint_forced_pass:
        for checkpoint in (coarse_checkpoint, refined_checkpoint):
            restored = _read_observation_checkpoint(checkpoint, identity)
            if restored is not None and restored[1].get("forced_pass") is True:
                checkpoint_forced_pass = True
                break

    if options.force_rescan and not active_checkpoint:
        # Mark a new forced pass as newer than any completed result before model
        # startup. If interrupted, either another forced invocation or a normal
        # invocation will resume this pass instead of returning the older final.
        _write_observation_checkpoint(
            coarse_checkpoint, identity, (), complete=False, forced_pass=True
        )
        _write_observation_checkpoint(
            refined_checkpoint,
            identity,
            (),
            windows=[],
            completed_windows=0,
            complete=False,
            forced_pass=True,
        )
        active_checkpoint = True
        checkpoint_forced_pass = True

    if not options.force_rescan and not active_checkpoint:
        try:
            cached = cache.load_result(identity)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            log.warning("Ignoring unreadable recognition cache: %s", exc)
            cached = None
        if cached is not None:
            rebuilt = rebuild_scan_result(
                cached,
                duration,
                logic=options.logic,
                miss_timeout=options.miss_timeout,
                pre_padding=options.pre_padding,
                post_padding=options.post_padding,
                merge_gap=options.merge_gap,
                require_cleavage=options.require_cleavage,
                cleavage_threshold=options.cleavage_threshold,
            )
            cached_stats = dict(rebuilt.stats)
            cached_stats["cache_hit"] = True
            rebuilt = replace(
                rebuilt,
                video=os.environ.get(
                    "PVE_SOURCE_VIDEO_PATH", str(options.video.resolve())
                ),
                targets=tuple(options.targets.keys()),
                video_fingerprint=video_fingerprint,
                reference_fingerprints=reference_fingerprints,
                stats=cached_stats,
            )
            cache.save_result(identity, rebuilt)
            write_scan_result(options.matches_json, rebuilt)
            log.info(
                "Recognition cache hit: %s (provider recorded: %s). Face inference skipped.",
                identity[:12],
                rebuilt.provider or "unknown",
            )
            if options.debug_dir is not None:
                log.warning("Debug frames are not regenerated on a cache hit; use --force-rescan.")
            _log_summary(
                log, rebuilt, duration, matches_json=options.matches_json, cache_hit=True
            )
            return rebuilt
    elif active_checkpoint:
        log.info(
            "A newer partial scan checkpoint exists; resuming it instead of using an older completed result."
        )

    started = time.perf_counter()
    try:
        engine = FaceEngine(engine_config)
        engine_report = engine.report()
        cleavage_detector = None
        if getattr(options, "require_cleavage", False):
            cleavage_config = options.cleavage_config()
            # NudeNetOnnx, not FastNudeDetector: the trained head is fitted on
            # crops produced by this exact decode path, so stage 1 must not be
            # swapped for an implementation with different letterboxing.
            from .proposals import NudeNetOnnx, resolve_model

            proposal_path, proposal_size = resolve_model(
                cleavage_config.proposal_model,
                str(options.cleavage_proposal_path) if options.cleavage_proposal_path else None,
            )
            proposal_detector = NudeNetOnnx(
                proposal_path, proposal_size, options.device,
                score_threshold=min(cleavage_config.covered_score_min,
                                    cleavage_config.exposed_score_min) * 0.5,
            )

            from .cleavage import CleavageHead, LLMCleavageHead, CleavageDetector
            if getattr(options, "cleavage_use_llm", False):
                head = LLMCleavageHead(options.cleavage_llm_endpoint)
                embedder = None
                head_mode = "llm"
            else:
                head = CleavageHead.load(cleavage_config.head_path)
                embedder = None
                if head.mode == "learned" and head.uses_embedding:
                    from .cleavage import ClipEmbedder
                    embedder = ClipEmbedder(cleavage_config.clip_model_path, options.device)
                head_mode = head.mode
            
            cleavage_detector = CleavageDetector(
                cleavage_config, proposal_detector, embedder, head
            )
            log.info(
                "Cleavage cascade ready: proposals=%s, head=%s, accept threshold=%.2f",
                cleavage_config.proposal_model,
                head_mode,
                options.cleavage_threshold,
            )
        provider = engine_report.providers
        log.info("ONNX Runtime providers available: %s", ", ".join(provider.available))
        log.info("Selected inference provider: %s", provider.selected)
        if provider.fallback_used or not provider.gpu_active:
            log.warning(
                "GPU inference is not active; selected provider is %s.", provider.selected
            )
        for warning in provider.warnings:
            log.warning("%s", warning)

        arrays = cache.load_arrays(identity)
        references_restored = arrays is not None and _restore_references(
            engine, arrays, options.targets
        )
        if references_restored:
            log.info("Loaded cached reference embeddings.")
        elif options.targets:
            reference_result = engine.load_references(options.targets)
        else:
            class DummyResult:
                warnings = []
                rejected = []
                count = 0
            reference_result = DummyResult()
            for warning in reference_result.warnings:
                log.warning("%s", warning)
            for rejected in reference_result.rejected:
                log.warning("Reference rejected (%s): %s", rejected.source, rejected.reason)
            cache.save_arrays(
                identity, _reference_arrays(reference_result, options.targets)
            )
            log.info("Prepared %d reference embedding(s).", reference_result.count)

        sampling_started = time.perf_counter()
        monitor = _GpuMonitor(provider.gpu_active)
        monitor.start()
        faces_detected = 0
        inference_seconds = 0.0
        detection_seconds = 0.0
        recognition_seconds = 0.0
        recognized_faces = 0
        processed_frame_count = 0
        resumed_from_checkpoint = False
        try:
            coarse_saved = _read_observation_checkpoint(coarse_checkpoint, identity)
            coarse_prefix: tuple[Observation, ...] = ()
            coarse_complete = False
            if coarse_saved is not None:
                coarse_prefix, coarse_payload = coarse_saved
                # Checkpoints written before partial-pass support represented a
                # complete pass and did not have an explicit flag.
                coarse_complete = bool(coarse_payload.get("complete", True))
                resumed_from_checkpoint = bool(coarse_prefix)

            if not coarse_complete:
                progress = _ProgressReporter(log, duration, "Coarse scan")

                coarse_start = 0.0
                if coarse_prefix:
                    coarse_start = coarse_prefix[-1].timestamp + 1.0 / options.scan_fps
                    log.info(
                        "Resuming coarse scan at %s after %d cached samples.",
                        _format_duration(coarse_start),
                        len(coarse_prefix),
                    )

                def checkpoint_coarse(
                    partial: Sequence[Observation],
                    _faces: int,
                    _inference: float,
                ) -> None:
                    merged = _deduplicate([*coarse_prefix, *partial])
                    _write_observation_checkpoint(
                        coarse_checkpoint,
                        identity,
                        merged,
                        complete=False,
                        forced_pass=checkpoint_forced_pass,
                    )

                if duration is not None and coarse_start >= duration - 1e-9:
                    coarse = coarse_prefix
                    log.info("Cached coarse samples already reach the video end.")
                else:
                    (
                        coarse_list,
                        face_count,
                        face_time,
                        detection_time,
                        recognition_time,
                        recognition_count,
                    ) = _scan_segment(
                        engine,
                        options.video,
                        fps=options.scan_fps,
                        phase="coarse",
                        hardware_decode=options.hardware_decode,
                        start=coarse_start,
                        video_info=video_info,
                        progress=progress,
                        checkpoint_callback=checkpoint_coarse,
                        max_size=options.max_size,
                        cleavage_detector=cleavage_detector,
                        cleavage_threshold=options.cleavage_threshold,
                        skip_face_analysis=not bool(options.targets),
                    )
                    processed_frame_count += len(coarse_list)
                    coarse = _deduplicate([*coarse_prefix, *coarse_list])
                    faces_detected += face_count
                    inference_seconds += face_time
                    detection_seconds += detection_time
                    recognition_seconds += recognition_time
                    recognized_faces += recognition_count
                _write_observation_checkpoint(
                    coarse_checkpoint,
                    identity,
                    coarse,
                    complete=True,
                    forced_pass=checkpoint_forced_pass,
                )
            else:
                coarse = coarse_prefix
                log.info("Resuming from cached coarse observations (%d frames).", len(coarse))

            context = max(2.0, options.miss_timeout + 1.0 / options.scan_fps)
            if options.refine_fps > options.scan_fps:
                windows = candidate_refinement_windows(
                    coarse,
                    duration,
                    lookback=context,
                    lookahead=context,
                    miss_timeout=options.miss_timeout,
                    merge_gap=context,
                    require_cleavage=getattr(options, "require_cleavage", False),
                    cleavage_threshold=options.cleavage_threshold,
                )
            else:
                windows = ()
            log.info(
                "Coarse matches: %d | adaptive refinement windows: %d",
                sum(
                    _evaluate_logic(
                        item,
                        options.logic,
                        getattr(options, "require_cleavage", False),
                        options.cleavage_threshold,
                    )
                    for item in coarse
                ),
                len(windows),
            )

            refined: list[Observation] = []
            completed_windows = 0
            refined_saved = _read_observation_checkpoint(
                refined_checkpoint, identity
            )
            if refined_saved is not None:
                try:
                    saved_observations, payload = refined_saved
                    saved_windows = tuple(
                        (float(item["start"]), float(item["end"]))
                        for item in payload.get("windows", ())
                    )
                    expected_windows = tuple((item.start, item.end) for item in windows)
                    if (
                        payload.get("scan_identity") == identity
                        and saved_windows == expected_windows
                    ):
                        refined = list(saved_observations)
                        completed_windows = _completed_window_count(
                            payload, len(windows)
                        )
                        if completed_windows:
                            resumed_from_checkpoint = True
                            log.info(
                                "Resuming adaptive refinement after %d/%d windows.",
                                completed_windows,
                                len(windows),
                            )
                        elif refined:
                            resumed_from_checkpoint = True
                except (
                    OSError,
                    TypeError,
                    ValueError,
                    OverflowError,
                    KeyError,
                    AttributeError,
                ):
                    refined = []
                    completed_windows = 0

            for index, window in enumerate(windows[completed_windows:], start=completed_windows):
                window_start = window.start
                partial_in_window = [
                    item
                    for item in refined
                    if window.start <= item.timestamp < window.end
                ]
                if partial_in_window:
                    window_start = max(item.timestamp for item in partial_in_window) + (
                        1.0 / options.refine_fps
                    )
                    window_start = min(window.end, window_start)
                    log.info(
                        "Resuming refinement %d/%d at %s after %d cached samples.",
                        index + 1,
                        len(windows),
                        _format_duration(window_start),
                        len(partial_in_window),
                    )
                if window_start >= window.end - 1e-9:
                    _write_observation_checkpoint(
                        refined_checkpoint,
                        identity,
                        refined,
                        windows=[item.to_dict() for item in windows],
                        completed_windows=index + 1,
                        complete=index + 1 == len(windows),
                        forced_pass=checkpoint_forced_pass,
                    )
                    continue
                log.info(
                    "Refining %d/%d: %s -> %s",
                    index + 1,
                    len(windows),
                    _format_duration(window.start),
                    _format_duration(window.end),
                )

                refined_prefix = tuple(refined)

                def checkpoint_refined(
                    partial: Sequence[Observation],
                    _faces: int,
                    _inference: float,
                    *,
                    window_index: int = index,
                    prefix: tuple[Observation, ...] = refined_prefix,
                ) -> None:
                    merged = _deduplicate([*prefix, *partial])
                    _write_observation_checkpoint(
                        refined_checkpoint,
                        identity,
                        merged,
                        windows=[item.to_dict() for item in windows],
                        completed_windows=window_index,
                        active_window=window_index,
                        complete=False,
                        forced_pass=checkpoint_forced_pass,
                    )

                (
                    observations,
                    face_count,
                    face_time,
                    detection_time,
                    recognition_time,
                    recognition_count,
                ) = _scan_segment(
                    engine,
                    options.video,
                    fps=options.refine_fps,
                    phase="refined",
                    hardware_decode=options.hardware_decode,
                    start=window_start,
                    end=window.end,
                    video_info=video_info,
                    progress=None,
                    checkpoint_callback=checkpoint_refined,
                    max_size=options.max_size,
                    cleavage_detector=cleavage_detector,
                    cleavage_threshold=options.cleavage_threshold,
                    skip_face_analysis=not bool(options.targets),
                )
                processed_frame_count += len(observations)
                refined = list(_deduplicate([*refined, *observations]))
                faces_detected += face_count
                inference_seconds += face_time
                detection_seconds += detection_time
                recognition_seconds += recognition_time
                recognized_faces += recognition_count
                _write_observation_checkpoint(
                    refined_checkpoint,
                    identity,
                    refined,
                    windows=[item.to_dict() for item in windows],
                    completed_windows=index + 1,
                    complete=index + 1 == len(windows),
                    forced_pass=checkpoint_forced_pass,
                )
            _write_observation_checkpoint(
                refined_checkpoint,
                identity,
                refined,
                windows=[item.to_dict() for item in windows],
                completed_windows=len(windows),
                complete=True,
                forced_pass=checkpoint_forced_pass,
            )
        finally:
            gpu_stats = monitor.stop()

        combined = _deduplicate(
            [item for item in coarse if not _inside(item.timestamp, windows)] + refined
        )
        intervals = build_intervals(
            combined,
            duration,
            logic=options.logic,
            miss_timeout=options.miss_timeout,
            pre_padding=options.pre_padding,
            post_padding=options.post_padding,
            merge_gap=options.merge_gap,
            require_cleavage=options.require_cleavage,
            cleavage_threshold=options.cleavage_threshold,
        )
        elapsed = time.perf_counter() - started
        sampling_elapsed = time.perf_counter() - sampling_started
        initialization_seconds = max(0.0, sampling_started - started)
        frame_count = processed_frame_count
        non_inference_seconds = max(0.0, sampling_elapsed - inference_seconds)
        stats: dict[str, Any] = {
            "cache_hit": False,
            "resumed_from_checkpoint": resumed_from_checkpoint,
            "benchmark_scope": "current_invocation",
            "frames_processed_this_invocation": frame_count,
            "coarse_observation_count": len(coarse),
            "refined_observation_count": len(refined),
            "observation_count": len(combined),
            "match_observation_count": sum(
                _evaluate_logic(
                    item,
                    options.logic,
                    options.require_cleavage,
                    options.cleavage_threshold,
                )
                for item in combined
            ),
            "faces_detected": faces_detected,
            "interval_count": len(intervals),
            "compilation_duration": math.fsum(item.duration for item in intervals),
            "analysis_seconds": elapsed,
            "initialization_seconds": initialization_seconds,
            "sampling_seconds": sampling_elapsed,
            "face_inference_seconds": inference_seconds,
            "face_detection_seconds": detection_seconds,
            "face_recognition_seconds": recognition_seconds,
            "decode_and_overhead_seconds": non_inference_seconds,
            "overall_analyzed_fps": (
                frame_count / sampling_elapsed if sampling_elapsed > 0 else None
            ),
            "total_pipeline_fps": frame_count / elapsed if elapsed > 0 else None,
            "face_inference_fps": (
                frame_count / inference_seconds if inference_seconds > 0 else None
            ),
            "face_detection_fps": (
                frame_count / detection_seconds if detection_seconds > 0 else None
            ),
            "recognized_face_count": recognized_faces,
            "face_recognition_embeddings_per_second": (
                recognized_faces / recognition_seconds
                if recognition_seconds > 0
                else None
            ),
            "decode_and_overhead_fps": (
                frame_count / non_inference_seconds if non_inference_seconds > 0 else None
            ),
            "realtime_factor": (
                duration / elapsed
                if duration is not None
                and elapsed > 0
                and not resumed_from_checkpoint
                else None
            ),
            "scan_realtime_factor": (
                duration / sampling_elapsed
                if duration is not None
                and sampling_elapsed > 0
                and not resumed_from_checkpoint
                else None
            ),
            "gpu": dict(gpu_stats),
            "video": {
                "duration": duration,
                "width": video_info.video.width,
                "height": video_info.video.height,
                "codec": video_info.video.codec_name,
                "source_fps": video_info.video.average_frame_rate,
                "audio_streams": len(video_info.audio_streams),
            },
        }
        display_video = os.environ.get("PVE_SOURCE_VIDEO_PATH", str(options.video.resolve()))
        result = ScanResult(
            video=display_video,
            targets=tuple(options.targets.keys()),
            settings=settings,
            provider=provider.selected,
            model=model_label,
            reference_fingerprints=reference_fingerprints,
            observations=combined,
            intervals=intervals,
            stats=stats,
            scan_identity=identity,
            video_fingerprint=video_fingerprint,
        )
        cache.save_result(identity, result)
        # Mark both checkpoints settled after the completed result is durable.
        # Their content stays available for diagnostics, but no longer wins
        # arbitration merely because the filesystem coarsens mtimes.
        _write_observation_checkpoint(
            coarse_checkpoint,
            identity,
            coarse,
            complete=True,
            forced_pass=False,
        )
        _write_observation_checkpoint(
            refined_checkpoint,
            identity,
            refined,
            windows=[item.to_dict() for item in windows],
            completed_windows=len(windows),
            complete=True,
            forced_pass=False,
        )
        write_scan_result(options.matches_json, result)
        _log_summary(
            log, result, duration, matches_json=options.matches_json, cache_hit=False
        )
        return result
    except KeyboardInterrupt:
        raise
    except (
        OSError,
        ValueError,
        TypeError,
        OverflowError,
        RuntimeError,
        FaceEngineError,
        VideoError,
    ) as exc:
        raise ScanRunError(str(exc)) from exc


def _log_summary(
    logger: logging.Logger,
    result: ScanResult,
    duration: float | None,
    *,
    matches_json: Path,
    cache_hit: bool,
) -> None:
    stats = result.stats
    analysis_seconds = 0.0 if cache_hit else float(stats.get("analysis_seconds", 0.0))
    speed = stats.get("realtime_factor")
    logger.info("Analysis time: %.1fs%s", analysis_seconds, " (cache hit)" if cache_hit else "")
    logger.info("Video duration: %s", _format_duration(duration))
    if speed is not None and not cache_hit:
        logger.info("Processing speed: %.2fx realtime", float(speed))
    logger.info(
        "Target-positive samples: %d",
        sum(
            _evaluate_logic(
                item,
                result.settings.get("logic"),
                result.settings.get("require_cleavage", False),
                result.settings.get("cleavage_threshold", DEFAULT_CLEAVAGE_THRESHOLD),
            )
            for item in result.observations
        ),
    )
    logger.info("Merged intervals: %d", len(result.intervals))
    logger.info(
        "Compilation duration: %s",
        _format_duration(math.fsum(item.duration for item in result.intervals)),
    )
    logger.info("Matches JSON: %s", matches_json)


__all__ = ["ScanOptions", "ScanRunError", "scan_video"]
