"""FFprobe metadata and sequential FFmpeg BGR frame sampling."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
from typing import BinaryIO, Callable, Iterator, Literal, Mapping

import numpy as np
from numpy.typing import NDArray


ImageBGR = NDArray[np.uint8]
HardwareAcceleration = Literal["auto", "cuda", "none"]


class VideoError(RuntimeError):
    """Base error for probing or decoding a video."""


class ExecutableNotFoundError(VideoError):
    """Raised when FFmpeg or FFprobe cannot be located."""


class FFprobeError(VideoError):
    """Raised when FFprobe cannot return usable video metadata."""


class VideoDecodeError(VideoError):
    """Raised when the FFmpeg decoding process fails."""


@dataclass(frozen=True, slots=True)
class VideoStreamInfo:
    index: int
    codec_name: str | None
    codec_long_name: str | None
    profile: str | None
    width: int
    height: int
    pixel_format: str | None
    average_frame_rate: float | None
    real_frame_rate: float | None
    duration_s: float | None
    start_time_s: float | None
    bit_rate: int | None
    rotation_degrees: int

    @property
    def display_width(self) -> int:
        return self.height if abs(self.rotation_degrees) % 180 == 90 else self.width

    @property
    def display_height(self) -> int:
        return self.width if abs(self.rotation_degrees) % 180 == 90 else self.height


@dataclass(frozen=True, slots=True)
class AudioStreamInfo:
    index: int
    codec_name: str | None
    channels: int | None
    sample_rate: int | None
    duration_s: float | None


@dataclass(frozen=True, slots=True)
class VideoInfo:
    path: Path
    format_name: str | None
    format_long_name: str | None
    duration_s: float | None
    size_bytes: int | None
    bit_rate: int | None
    video: VideoStreamInfo
    audio_streams: tuple[AudioStreamInfo, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "path": str(self.path),
            "format_name": self.format_name,
            "format_long_name": self.format_long_name,
            "duration_s": self.duration_s,
            "size_bytes": self.size_bytes,
            "bit_rate": self.bit_rate,
            "video": {
                "index": self.video.index,
                "codec_name": self.video.codec_name,
                "codec_long_name": self.video.codec_long_name,
                "profile": self.video.profile,
                "width": self.video.width,
                "height": self.video.height,
                "display_width": self.video.display_width,
                "display_height": self.video.display_height,
                "pixel_format": self.video.pixel_format,
                "average_frame_rate": self.video.average_frame_rate,
                "real_frame_rate": self.video.real_frame_rate,
                "duration_s": self.video.duration_s,
                "start_time_s": self.video.start_time_s,
                "bit_rate": self.video.bit_rate,
                "rotation_degrees": self.video.rotation_degrees,
            },
            "audio_streams": [
                {
                    "index": stream.index,
                    "codec_name": stream.codec_name,
                    "channels": stream.channels,
                    "sample_rate": stream.sample_rate,
                    "duration_s": stream.duration_s,
                }
                for stream in self.audio_streams
            ],
        }


@dataclass(frozen=True, slots=True)
class VideoSegment:
    start_s: float = 0.0
    end_s: float | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.start_s) or self.start_s < 0.0:
            raise ValueError("segment start_s must be finite and non-negative")
        if self.end_s is not None:
            if not math.isfinite(self.end_s) or self.end_s <= self.start_s:
                raise ValueError("segment end_s must be finite and greater than start_s")

    @property
    def duration_s(self) -> float | None:
        return None if self.end_s is None else self.end_s - self.start_s


@dataclass(frozen=True, slots=True)
class VideoSamplerConfig:
    fps: float = 2.0
    start_s: float = 0.0
    end_s: float | None = None
    ffmpeg_path: str | Path = "ffmpeg"
    ffprobe_path: str | Path = "ffprobe"
    hardware_acceleration: HardwareAcceleration = "none"
    autorotate: bool = True
    decoder_threads: int | None = None
    progress_interval_s: float = 1.0
    terminate_timeout_s: float = 3.0
    probe_timeout_s: float = 60.0
    max_size: int | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.fps) or self.fps <= 0.0:
            raise ValueError("fps must be finite and greater than zero")
        VideoSegment(self.start_s, self.end_s)
        acceleration = str(self.hardware_acceleration).lower()
        if acceleration not in {"none", "auto", "cuda"}:
            raise ValueError("hardware_acceleration must be none, auto, or cuda")
        object.__setattr__(self, "hardware_acceleration", acceleration)
        if self.decoder_threads is not None and self.decoder_threads < 1:
            raise ValueError("decoder_threads must be at least 1")
        if self.progress_interval_s <= 0.0:
            raise ValueError("progress_interval_s must be greater than zero")
        if self.terminate_timeout_s <= 0.0:
            raise ValueError("terminate_timeout_s must be greater than zero")
        if self.probe_timeout_s <= 0.0:
            raise ValueError("probe_timeout_s must be greater than zero")


@dataclass(frozen=True, slots=True)
class SampledFrame:
    index: int
    timestamp_s: float
    image_bgr: ImageBGR


@dataclass(frozen=True, slots=True)
class SamplingProgress:
    frames_emitted: int
    estimated_frames: int | None
    timestamp_s: float
    segment_start_s: float
    segment_end_s: float | None
    percent: float | None
    wall_elapsed_s: float
    effective_sample_fps: float
    realtime_factor: float


ProgressCallback = Callable[[SamplingProgress], None]


@dataclass(frozen=True, slots=True)
class SamplingReport:
    segment: VideoSegment
    fps: float
    frames_emitted: int
    first_timestamp_s: float | None
    last_timestamp_s: float | None
    wall_elapsed_s: float
    source_span_s: float
    effective_sample_fps: float
    realtime_factor: float
    completed: bool
    cancelled: bool
    return_code: int | None
    command: tuple[str, ...]
    error: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "segment": {
                "start_s": self.segment.start_s,
                "end_s": self.segment.end_s,
            },
            "fps": self.fps,
            "frames_emitted": self.frames_emitted,
            "first_timestamp_s": self.first_timestamp_s,
            "last_timestamp_s": self.last_timestamp_s,
            "wall_elapsed_s": self.wall_elapsed_s,
            "source_span_s": self.source_span_s,
            "effective_sample_fps": self.effective_sample_fps,
            "realtime_factor": self.realtime_factor,
            "completed": self.completed,
            "cancelled": self.cancelled,
            "return_code": self.return_code,
            "command": list(self.command),
            "error": self.error,
        }


def probe_video(
    path: str | Path,
    ffprobe_path: str | Path = "ffprobe",
    *,
    timeout_s: float = 60.0,
) -> VideoInfo:
    """Read container and stream metadata with FFprobe JSON output."""

    if not math.isfinite(timeout_s) or timeout_s <= 0.0:
        raise ValueError("timeout_s must be finite and greater than zero")
    source = Path(path).expanduser()
    if not source.is_file():
        raise FFprobeError(f"Video file does not exist: {source}")
    executable = _resolve_executable(ffprobe_path, "FFprobe")
    command = [
        executable,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(source),
    ]
    try:
        completed = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=timeout_s,
            creationflags=_creation_flags(),
        )
    except subprocess.TimeoutExpired as exc:
        raise FFprobeError(f"FFprobe timed out after {timeout_s:g} seconds") from exc
    except OSError as exc:
        raise FFprobeError(f"Could not start FFprobe: {exc}") from exc

    stderr = completed.stderr.decode("utf-8", errors="replace").strip()
    if completed.returncode != 0:
        raise FFprobeError(
            f"FFprobe failed with exit code {completed.returncode}: "
            f"{stderr or 'no error output'}"
        )
    try:
        payload = json.loads(completed.stdout.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FFprobeError(f"FFprobe returned invalid JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise FFprobeError("FFprobe JSON root was not an object")
    return _parse_probe_payload(source, payload)


class FFmpegVideoSampler:
    """Decode fixed-rate BGR frames sequentially through one FFmpeg process."""

    def __init__(
        self,
        path: str | Path,
        config: VideoSamplerConfig | None = None,
        *,
        video_info: VideoInfo | None = None,
    ) -> None:
        self.path = Path(path).expanduser()
        self.config = config or VideoSamplerConfig()
        if not self.path.is_file():
            raise VideoDecodeError(f"Video file does not exist: {self.path}")
        self._ffmpeg = _resolve_executable(self.config.ffmpeg_path, "FFmpeg")
        self.video_info = video_info or probe_video(
            self.path,
            self.config.ffprobe_path,
            timeout_s=self.config.probe_timeout_s,
        )
        if self.video_info.path != self.path:
            try:
                same_source = self.video_info.path.resolve() == self.path.resolve()
            except OSError:
                same_source = False
            if not same_source:
                raise ValueError("video_info belongs to a different source path")
        self.last_report: SamplingReport | None = None
        self._cancel_event = threading.Event()
        self._state_lock = threading.Lock()
        self._active_process: subprocess.Popen[bytes] | None = None

    @property
    def info(self) -> VideoInfo:
        """Alias used by scanners that expose their source metadata."""

        return self.video_info

    def _get_scaled_dimensions(self) -> tuple[int, int]:
        width = (
            self.video_info.video.display_width
            if self.config.autorotate
            else self.video_info.video.width
        )
        height = (
            self.video_info.video.display_height
            if self.config.autorotate
            else self.video_info.video.height
        )
        if self.config.max_size is not None and max(width, height) > self.config.max_size:
            scale = self.config.max_size / max(width, height)
            width = int((width * scale) / 2) * 2
            height = int((height * scale) / 2) * 2
        return width, height

    def cancel(self) -> None:
        """Request cancellation and terminate an active FFmpeg child process."""

        self._cancel_event.set()
        with self._state_lock:
            process = self._active_process
        if process is not None and process.poll() is None:
            try:
                process.terminate()
            except OSError:
                pass

    def build_command(self, segment: VideoSegment | None = None) -> tuple[str, ...]:
        """Return the exact argument vector used for a sampling process."""

        resolved = self._resolve_segment(segment)
        config = self.config
        command: list[str] = [
            self._ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
        ]
        if config.hardware_acceleration != "none":
            command.extend(["-hwaccel", config.hardware_acceleration])
        if not config.autorotate:
            command.append("-noautorotate")
        if resolved.start_s > 0.0:
            command.extend(["-ss", _number_argument(resolved.start_s)])
        if config.decoder_threads is not None:
            command.extend(["-threads", str(config.decoder_threads)])
        command.extend(["-i", str(self.path)])
        if resolved.end_s is not None:
            command.extend(
                ["-t", _number_argument(resolved.end_s - resolved.start_s)]
            )
        command.extend(["-map", f"0:{self.video_info.video.index}"])
        vf_filters = []
        if config.max_size is not None:
            width, height = self._get_scaled_dimensions()
            vf_filters.append(f"scale={width}:{height}")
        vf_filters.append(f"fps={_number_argument(config.fps)}")

        command.extend(
            [
                "-an",
                "-sn",
                "-dn",
                "-vf",
                ",".join(vf_filters),
                "-pix_fmt",
                "bgr24",
                "-f",
                "rawvideo",
                "pipe:1",
            ]
        )
        return tuple(command)

    def iter_frames(
        self,
        segment: VideoSegment | None = None,
        *,
        start_s: float | None = None,
        end_s: float | None = None,
        progress_callback: ProgressCallback | None = None,
        stop_event: threading.Event | None = None,
    ) -> Iterator[SampledFrame]:
        """Yield sampled frames with timestamps relative to the source video.

        ``segment`` and ``start_s``/``end_s`` are alternative interfaces and may
        not be combined.
        """

        if segment is not None and (start_s is not None or end_s is not None):
            raise ValueError("pass either segment or start_s/end_s, not both")
        if segment is None and (start_s is not None or end_s is not None):
            segment = VideoSegment(
                self.config.start_s if start_s is None else start_s,
                self.config.end_s if end_s is None else end_s,
            )
        resolved = self._resolve_segment(segment)
        return self._frame_generator(resolved, progress_callback, stop_event)

    def _frame_generator(
        self,
        segment: VideoSegment,
        progress_callback: ProgressCallback | None,
        stop_event: threading.Event | None,
    ) -> Iterator[SampledFrame]:
        config = self.config
        command = self.build_command(segment)
        width, height = self._get_scaled_dimensions()
        frame_bytes = width * height * 3
        if frame_bytes <= 0:
            raise VideoDecodeError(f"Invalid decoded frame dimensions: {width}x{height}")

        with self._state_lock:
            if self._active_process is not None:
                raise VideoDecodeError("This sampler is already decoding another segment")
            self._cancel_event.clear()

        frame_count = 0
        first_timestamp: float | None = None
        last_timestamp: float | None = None
        process: subprocess.Popen[bytes] | None = None
        return_code: int | None = None
        completed = False
        cancelled = False
        error: str | None = None
        start_wall = time.monotonic()
        last_progress_wall = start_wall
        estimated_frames = _estimated_frame_count(segment, config.fps)

        with tempfile.TemporaryFile(mode="w+b") as stderr_file:
            try:
                process = subprocess.Popen(
                    list(command),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=stderr_file,
                    creationflags=_creation_flags(),
                )
                with self._state_lock:
                    self._active_process = process
                assert process.stdout is not None

                while True:
                    if self._cancel_event.is_set() or (
                        stop_event is not None and stop_event.is_set()
                    ):
                        cancelled = True
                        break
                    try:
                        raw = _read_exact(process.stdout, frame_bytes)
                    except VideoDecodeError:
                        if self._cancel_event.is_set() or (
                            stop_event is not None and stop_event.is_set()
                        ):
                            cancelled = True
                            break
                        raise
                    if raw is None:
                        cancelled = self._cancel_event.is_set() or (
                            stop_event is not None and stop_event.is_set()
                        )
                        break
                    timestamp = segment.start_s + (frame_count / config.fps)
                    if segment.end_s is not None and timestamp >= segment.end_s + 1e-7:
                        break
                    image = np.frombuffer(raw, dtype=np.uint8).reshape(
                        (height, width, 3)
                    )
                    sampled = SampledFrame(frame_count, timestamp, image)
                    frame_count += 1
                    if first_timestamp is None:
                        first_timestamp = timestamp
                    last_timestamp = timestamp

                    now = time.monotonic()
                    if (
                        progress_callback is not None
                        and now - last_progress_wall >= config.progress_interval_s
                    ):
                        progress_callback(
                            _make_progress(
                                segment,
                                config.fps,
                                frame_count,
                                estimated_frames,
                                timestamp,
                                now - start_wall,
                            )
                        )
                        last_progress_wall = now
                    yield sampled

                if cancelled:
                    _terminate_process(process, config.terminate_timeout_s)
                else:
                    process.stdout.close()
                    return_code = process.wait()
                    if return_code != 0:
                        stderr = _read_stderr(stderr_file)
                        raise VideoDecodeError(
                            f"FFmpeg failed with exit code {return_code}: "
                            f"{stderr or 'no error output'}"
                        )
                    completed = True

                if progress_callback is not None:
                    elapsed = max(time.monotonic() - start_wall, 1e-9)
                    final_timestamp = (
                        last_timestamp if last_timestamp is not None else segment.start_s
                    )
                    progress_callback(
                        _make_progress(
                            segment,
                            config.fps,
                            frame_count,
                            estimated_frames,
                            final_timestamp,
                            elapsed,
                            force_complete=completed,
                        )
                    )
            except KeyboardInterrupt:
                cancelled = True
                error = "interrupted by user"
                if process is not None:
                    _terminate_process(process, config.terminate_timeout_s)
                raise
            except GeneratorExit:
                cancelled = True
                if process is not None:
                    _terminate_process(process, config.terminate_timeout_s)
                raise
            except OSError as exc:
                error = str(exc)
                if process is not None:
                    _terminate_process(process, config.terminate_timeout_s)
                raise VideoDecodeError(f"Could not run FFmpeg: {exc}") from exc
            except Exception as exc:
                error = str(exc)
                if process is not None and process.poll() is None:
                    _terminate_process(process, config.terminate_timeout_s)
                raise
            finally:
                if process is not None:
                    return_code = process.poll()
                    if process.stdout is not None and not process.stdout.closed:
                        process.stdout.close()
                    if return_code is None:
                        _terminate_process(process, config.terminate_timeout_s)
                        return_code = process.poll()
                with self._state_lock:
                    if self._active_process is process:
                        self._active_process = None

                elapsed = max(time.monotonic() - start_wall, 0.0)
                source_span = min(
                    frame_count / config.fps,
                    segment.duration_s
                    if segment.duration_s is not None
                    else frame_count / config.fps,
                )
                self.last_report = SamplingReport(
                    segment=segment,
                    fps=config.fps,
                    frames_emitted=frame_count,
                    first_timestamp_s=first_timestamp,
                    last_timestamp_s=last_timestamp,
                    wall_elapsed_s=elapsed,
                    source_span_s=source_span,
                    effective_sample_fps=(frame_count / elapsed if elapsed > 0 else 0.0),
                    realtime_factor=(source_span / elapsed if elapsed > 0 else 0.0),
                    completed=completed,
                    cancelled=cancelled,
                    return_code=return_code,
                    command=command,
                    error=error,
                )

    def _resolve_segment(self, supplied: VideoSegment | None) -> VideoSegment:
        segment = supplied or VideoSegment(self.config.start_s, self.config.end_s)
        duration = self.video_info.duration_s
        end = segment.end_s
        if duration is not None:
            if segment.start_s >= duration:
                raise ValueError(
                    f"segment starts at {segment.start_s:g}s, beyond video duration "
                    f"{duration:g}s"
                )
            end = duration if end is None else min(end, duration)
        return VideoSegment(segment.start_s, end)


def _parse_probe_payload(path: Path, payload: Mapping[str, object]) -> VideoInfo:
    raw_streams = payload.get("streams")
    if not isinstance(raw_streams, list):
        raise FFprobeError("FFprobe JSON contains no streams array")
    streams = [item for item in raw_streams if isinstance(item, Mapping)]
    video_candidates = [
        stream for stream in streams if stream.get("codec_type") == "video"
    ]
    if not video_candidates:
        raise FFprobeError("Input contains no video stream")
    non_pictures = [
        stream
        for stream in video_candidates
        if not _is_attached_picture(stream.get("disposition"))
    ]
    if not non_pictures:
        raise FFprobeError(f"No playable video stream found in '{path}'")
    # Match the renderer's stream choice: prefer ffprobe's default flag while
    # retaining source order when no stream is marked default.
    non_pictures.sort(
        key=lambda stream: not (
            isinstance(stream.get("disposition"), Mapping)
            and _as_int(stream["disposition"].get("default")) == 1
        )
    )
    raw_video = non_pictures[0]

    width = _as_int(raw_video.get("width"))
    height = _as_int(raw_video.get("height"))
    index = _as_int(raw_video.get("index"))
    if width is None or height is None or width <= 0 or height <= 0 or index is None:
        raise FFprobeError("Selected video stream has invalid dimensions or index")

    stream_duration = _duration_value(raw_video)
    format_value = payload.get("format")
    raw_format = format_value if isinstance(format_value, Mapping) else {}
    format_duration = _duration_value(raw_format)
    duration = format_duration if format_duration is not None else stream_duration
    rotation = _rotation_value(raw_video)
    video = VideoStreamInfo(
        index=index,
        codec_name=_as_string(raw_video.get("codec_name")),
        codec_long_name=_as_string(raw_video.get("codec_long_name")),
        profile=_as_string(raw_video.get("profile")),
        width=width,
        height=height,
        pixel_format=_as_string(raw_video.get("pix_fmt")),
        average_frame_rate=_fraction_value(raw_video.get("avg_frame_rate")),
        real_frame_rate=_fraction_value(raw_video.get("r_frame_rate")),
        duration_s=stream_duration,
        start_time_s=_as_float(raw_video.get("start_time")),
        bit_rate=_as_int(raw_video.get("bit_rate")),
        rotation_degrees=rotation,
    )

    audio_streams: list[AudioStreamInfo] = []
    for raw_audio in streams:
        if raw_audio.get("codec_type") != "audio":
            continue
        audio_index = _as_int(raw_audio.get("index"))
        if audio_index is None:
            continue
        audio_streams.append(
            AudioStreamInfo(
                index=audio_index,
                codec_name=_as_string(raw_audio.get("codec_name")),
                channels=_as_int(raw_audio.get("channels")),
                sample_rate=_as_int(raw_audio.get("sample_rate")),
                duration_s=_duration_value(raw_audio),
            )
        )

    return VideoInfo(
        path=path,
        format_name=_as_string(raw_format.get("format_name")),
        format_long_name=_as_string(raw_format.get("format_long_name")),
        duration_s=duration,
        size_bytes=_as_int(raw_format.get("size")),
        bit_rate=_as_int(raw_format.get("bit_rate")),
        video=video,
        audio_streams=tuple(audio_streams),
    )


def _resolve_executable(value: str | Path, display_name: str) -> str:
    supplied = str(value)
    has_directory = bool(Path(supplied).parent != Path("."))
    if has_directory or Path(supplied).is_absolute():
        path = Path(supplied).expanduser()
        if not path.is_file():
            raise ExecutableNotFoundError(f"{display_name} executable not found: {path}")
        return str(path)
    resolved = shutil.which(supplied)
    if resolved is None:
        raise ExecutableNotFoundError(
            f"{display_name} executable '{supplied}' was not found on PATH"
        )
    return resolved


def _creation_flags() -> int:
    return int(getattr(subprocess, "CREATE_NO_WINDOW", 0)) if os.name == "nt" else 0


def _read_exact(stream: BinaryIO, size: int) -> bytes | None:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            if not chunks:
                return None
            received = size - remaining
            raise VideoDecodeError(
                f"FFmpeg ended partway through a raw frame ({received}/{size} bytes)"
            )
        chunks.append(chunk)
        remaining -= len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _terminate_process(process: subprocess.Popen[bytes], timeout_s: float) -> None:
    if process.poll() is not None:
        return
    try:
        process.terminate()
    except OSError:
        try:
            process.kill()
        except OSError:
            return
    try:
        process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
            process.wait(timeout=timeout_s)
        except (OSError, subprocess.TimeoutExpired):
            pass


def _read_stderr(stderr_file: BinaryIO, limit: int = 65_536) -> str:
    try:
        stderr_file.seek(0, os.SEEK_END)
        size = stderr_file.tell()
        stderr_file.seek(max(0, size - limit))
        raw = stderr_file.read(limit)
        return bytes(raw).decode("utf-8", errors="replace").strip()
    except (OSError, ValueError, TypeError):
        return ""


def _make_progress(
    segment: VideoSegment,
    fps: float,
    frame_count: int,
    estimated_frames: int | None,
    timestamp: float,
    elapsed: float,
    *,
    force_complete: bool = False,
) -> SamplingProgress:
    source_span = frame_count / fps
    if segment.duration_s is not None:
        source_span = min(source_span, segment.duration_s)
        percent = min(1.0, source_span / segment.duration_s)
        if force_complete:
            percent = 1.0
    else:
        percent = None
    elapsed = max(elapsed, 1e-9)
    return SamplingProgress(
        frames_emitted=frame_count,
        estimated_frames=estimated_frames,
        timestamp_s=timestamp,
        segment_start_s=segment.start_s,
        segment_end_s=segment.end_s,
        percent=percent,
        wall_elapsed_s=elapsed,
        effective_sample_fps=frame_count / elapsed,
        realtime_factor=source_span / elapsed,
    )


def _estimated_frame_count(segment: VideoSegment, fps: float) -> int | None:
    if segment.duration_s is None:
        return None
    return max(0, int(math.ceil(segment.duration_s * fps - 1e-9)))


def _number_argument(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError("FFmpeg numeric arguments must be finite")
    return format(value, ".12g")


def _as_string(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _as_float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _as_int(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _fraction_value(value: object) -> float | None:
    if not isinstance(value, str):
        return _as_float(value)
    if "/" not in value:
        return _as_float(value)
    numerator_text, denominator_text = value.split("/", 1)
    numerator = _as_float(numerator_text)
    denominator = _as_float(denominator_text)
    if numerator is None or denominator in {None, 0.0}:
        return None
    return numerator / denominator


def _duration_value(container: Mapping[str, object]) -> float | None:
    direct = _as_float(container.get("duration"))
    if direct is not None and direct >= 0.0:
        return direct
    tags_value = container.get("tags")
    if not isinstance(tags_value, Mapping):
        return None
    text = tags_value.get("DURATION") or tags_value.get("duration")
    if not isinstance(text, str):
        return None
    pieces = text.split(":")
    if len(pieces) != 3:
        return _as_float(text)
    hours = _as_float(pieces[0])
    minutes = _as_float(pieces[1])
    seconds = _as_float(pieces[2])
    if hours is None or minutes is None or seconds is None:
        return None
    return hours * 3600.0 + minutes * 60.0 + seconds


def _rotation_value(stream: Mapping[str, object]) -> int:
    tags_value = stream.get("tags")
    if isinstance(tags_value, Mapping):
        tag_rotation = _as_float(tags_value.get("rotate"))
        if tag_rotation is not None:
            return int(round(tag_rotation)) % 360
    side_data = stream.get("side_data_list")
    if isinstance(side_data, list):
        for item in side_data:
            if isinstance(item, Mapping):
                rotation = _as_float(item.get("rotation"))
                if rotation is not None:
                    return int(round(rotation)) % 360
    return 0


def _is_attached_picture(disposition: object) -> bool:
    return (
        isinstance(disposition, Mapping)
        and _as_int(disposition.get("attached_pic")) == 1
    )


__all__ = [
    "AudioStreamInfo",
    "ExecutableNotFoundError",
    "FFmpegVideoSampler",
    "FFprobeError",
    "HardwareAcceleration",
    "ImageBGR",
    "ProgressCallback",
    "SampledFrame",
    "SamplingProgress",
    "SamplingReport",
    "VideoDecodeError",
    "VideoError",
    "VideoInfo",
    "VideoSamplerConfig",
    "VideoSegment",
    "VideoStreamInfo",
    "probe_video",
]
