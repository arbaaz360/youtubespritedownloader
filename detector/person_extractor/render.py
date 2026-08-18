"""FFmpeg-based compilation rendering.

The scanner deliberately persists recognition results separately from rendering.
This module consumes those time intervals and produces a compilation without any
dependency on the face-recognition stack.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import math
import os
import signal
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_LOG = logging.getLogger(__name__)
_MP4_SUFFIXES = {".mp4", ".mov"}
_SUPPORTED_SUFFIXES = _MP4_SUFFIXES | {".mkv"}


class RenderError(RuntimeError):
    """Raised when probing or rendering cannot be completed safely."""


class RenderInterrupted(KeyboardInterrupt):
    """Raised after an active FFmpeg process has been stopped on Ctrl+C."""


@dataclass(frozen=True, slots=True)
class StreamInfo:
    """The subset of stream metadata needed to render a compilation."""

    index: int
    codec_name: str
    codec_type: str
    width: int | None = None
    height: int | None = None
    pixel_format: str | None = None
    frame_rate: float | None = None


@dataclass(frozen=True, slots=True)
class MediaInfo:
    """Metadata reported by ffprobe for the selected video and audio streams."""

    path: Path
    duration: float
    format_names: tuple[str, ...]
    video: StreamInfo
    audio: StreamInfo | None
    video_stream_count: int
    audio_stream_count: int


@dataclass(frozen=True, slots=True)
class RenderResult:
    """Summary of a completed compilation render."""

    output: Path
    mode: str
    encoder: str
    duration: float
    requested_duration: float
    elapsed: float
    interval_count: int

    @property
    def duration_seconds(self) -> float:
        """Compatibility alias for callers that prefer explicit units."""

        return self.duration

    @property
    def elapsed_seconds(self) -> float:
        """Compatibility alias for callers that prefer explicit units."""

        return self.elapsed

    @property
    def output_duration(self) -> float:
        """Compatibility alias used by the command-line status report."""

        return self.duration


@dataclass(frozen=True, slots=True)
class _Interval:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def _display_command(args: Sequence[str]) -> str:
    """Return a diagnostic representation without invoking a command shell."""

    return subprocess.list2cmdline([str(arg) for arg in args])


def _stop_process(process: subprocess.Popen[str]) -> None:
    """Ask a subprocess group to stop, escalating only when it does not exit."""

    if process.poll() is not None:
        return

    try:
        if os.name == "nt":
            process.send_signal(signal.CTRL_BREAK_EVENT)  # type: ignore[attr-defined]
        else:
            os.killpg(process.pid, signal.SIGINT)
        process.wait(timeout=3)
        return
    except (OSError, ProcessLookupError, subprocess.TimeoutExpired):
        pass

    try:
        process.terminate()
        process.wait(timeout=2)
        return
    except (OSError, subprocess.TimeoutExpired):
        pass

    try:
        process.kill()
        process.wait(timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        pass


def _run_process(
    args: Sequence[str | os.PathLike[str]],
    *,
    description: str,
    logger: logging.Logger,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run a list-form command with Unicode-safe capture and clean interruption."""

    command = [os.fspath(arg) for arg in args]
    logger.debug("Running %s: %s", description, _display_command(command))

    creationflags = 0
    start_new_session = False
    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        start_new_session = True

    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
            start_new_session=start_new_session,
        )
    except FileNotFoundError as exc:
        raise RenderError(
            f"Required executable was not found: {command[0]!r}. "
            "Install FFmpeg or pass the correct executable path."
        ) from exc
    except OSError as exc:
        raise RenderError(f"Could not start {description}: {exc}") from exc

    try:
        stdout, stderr = process.communicate()
    except KeyboardInterrupt:
        logger.warning("Interrupted; stopping %s...", description)
        _stop_process(process)
        raise RenderInterrupted(f"Interrupted while {description}.") from None

    completed = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
    if check and completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        if len(detail) > 4_000:
            detail = "..." + detail[-4_000:]
        message = f"{description.capitalize()} failed with exit code {completed.returncode}."
        if detail:
            message += f"\n{detail}"
        raise RenderError(message)
    return completed


def _parse_rate(value: Any) -> float | None:
    if not value or value == "0/0":
        return None
    try:
        numerator, denominator = str(value).split("/", 1)
        denominator_value = float(denominator)
        if denominator_value == 0:
            return None
        rate = float(numerator) / denominator_value
        return rate if math.isfinite(rate) and rate > 0 else None
    except (TypeError, ValueError):
        return None


def _positive_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) and parsed > 0 else None


def probe_media(
    path: str | os.PathLike[str],
    *,
    ffprobe_path: str | os.PathLike[str] = "ffprobe",
    logger: logging.Logger | None = None,
) -> MediaInfo:
    """Inspect a media file with ffprobe and select its primary A/V streams."""

    log = logger or _LOG
    media_path = Path(path).expanduser().resolve()
    if not media_path.is_file():
        raise RenderError(f"Input video does not exist or is not a file: {media_path}")

    result = _run_process(
        [
            ffprobe_path,
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            media_path,
        ],
        description=f"probing {media_path.name}",
        logger=log,
    )
    try:
        payload = json.loads(result.stdout)
    except (json.JSONDecodeError, TypeError) as exc:
        raise RenderError(f"ffprobe returned invalid JSON for {media_path}: {exc}") from exc

    raw_streams = payload.get("streams")
    if not isinstance(raw_streams, list):
        raise RenderError(f"ffprobe did not report streams for {media_path}")

    video_streams = [
        stream
        for stream in raw_streams
        if stream.get("codec_type") == "video"
        and not bool((stream.get("disposition") or {}).get("attached_pic"))
    ]
    audio_streams = [stream for stream in raw_streams if stream.get("codec_type") == "audio"]
    if not video_streams:
        raise RenderError(f"No playable video stream was found in {media_path}")

    # Prefer streams marked default, retaining original stream order otherwise.
    video_streams.sort(key=lambda item: not bool((item.get("disposition") or {}).get("default")))
    audio_streams.sort(key=lambda item: not bool((item.get("disposition") or {}).get("default")))
    raw_video = video_streams[0]
    raw_audio = audio_streams[0] if audio_streams else None

    format_data = payload.get("format") or {}
    duration = _positive_float(format_data.get("duration"))
    if duration is None:
        durations = [_positive_float(stream.get("duration")) for stream in raw_streams]
        known_durations = [value for value in durations if value is not None]
        duration = max(known_durations, default=None)
    if duration is None:
        raise RenderError(f"ffprobe could not determine the duration of {media_path}")

    def to_stream_info(stream: Mapping[str, Any]) -> StreamInfo:
        try:
            index = int(stream["index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RenderError(f"ffprobe reported a stream without a valid index for {media_path}") from exc
        return StreamInfo(
            index=index,
            codec_name=str(stream.get("codec_name") or "unknown").lower(),
            codec_type=str(stream.get("codec_type") or "unknown"),
            width=int(stream["width"]) if stream.get("width") is not None else None,
            height=int(stream["height"]) if stream.get("height") is not None else None,
            pixel_format=str(stream["pix_fmt"]) if stream.get("pix_fmt") else None,
            frame_rate=_parse_rate(stream.get("avg_frame_rate") or stream.get("r_frame_rate")),
        )

    formats = tuple(
        part.strip().lower()
        for part in str(format_data.get("format_name") or "").split(",")
        if part.strip()
    )
    return MediaInfo(
        path=media_path,
        duration=duration,
        format_names=formats,
        video=to_stream_info(raw_video),
        audio=to_stream_info(raw_audio) if raw_audio is not None else None,
        video_stream_count=len(video_streams),
        audio_stream_count=len(audio_streams),
    )


def _read_interval_value(item: object, key: str) -> Any:
    if isinstance(item, Mapping):
        if key not in item:
            raise RenderError(f"An interval is missing its {key!r} value: {item!r}")
        return item[key]
    try:
        return getattr(item, key)
    except AttributeError as exc:
        raise RenderError(
            f"Intervals must be mappings or objects with start/end attributes; got {item!r}"
        ) from exc


def _normalise_intervals(
    intervals: Sequence[object],
    *,
    media_duration: float,
    frame_rate: float | None,
    logger: logging.Logger,
) -> list[_Interval]:
    normalised: list[_Interval] = []
    for position, item in enumerate(intervals, start=1):
        try:
            start = float(_read_interval_value(item, "start"))
            end = float(_read_interval_value(item, "end"))
        except (TypeError, ValueError) as exc:
            raise RenderError(f"Interval {position} has non-numeric start/end values") from exc
        if not math.isfinite(start) or not math.isfinite(end):
            raise RenderError(f"Interval {position} contains a non-finite timestamp")
        if end < start:
            raise RenderError(
                f"Interval {position} has end before start (received {start:.6f} -> {end:.6f})"
            )
        if end == start:
            # An isolated positive with zero user padding is valid temporal
            # evidence but has no mathematical duration. Preserve one source
            # frame instead of failing the entire compilation.
            frame_duration = 1.0 / (frame_rate or 30.0)
            end = min(media_duration, start + frame_duration)
            logger.warning(
                "Expanded zero-duration interval %d to one source frame (%.6fs).",
                position,
                frame_duration,
            )
        clipped_start = max(0.0, start)
        clipped_end = min(media_duration, end)
        if clipped_start != start or clipped_end != end:
            logger.warning(
                "Clamped interval %d from %.3f-%.3f to the source duration (%.3f-%.3f).",
                position,
                start,
                end,
                clipped_start,
                clipped_end,
            )
        if clipped_start >= media_duration or clipped_end <= clipped_start:
            logger.warning("Skipping interval %d because it falls outside the source video.", position)
            continue
        normalised.append(_Interval(clipped_start, clipped_end))

    normalised.sort(key=lambda item: (item.start, item.end))
    merged: list[_Interval] = []
    for item in normalised:
        if merged and item.start <= merged[-1].end:
            previous = merged[-1]
            merged[-1] = _Interval(previous.start, max(previous.end, item.end))
        else:
            merged.append(item)
    if len(merged) != len(normalised):
        logger.warning(
            "Merged %d overlapping render intervals into %d non-overlapping clips.",
            len(normalised),
            len(merged),
        )
    if not merged:
        raise RenderError("There are no in-range, positive-duration intervals to render.")
    return merged


def _assert_stream_copy_compatible(media: MediaInfo, output: Path) -> None:
    suffix = output.suffix.lower()
    if suffix not in _SUPPORTED_SUFFIXES:
        raise RenderError(
            f"Fast stream-copy output is not supported for {suffix or 'a file without an extension'}. "
            "Use .mp4, .mov, or .mkv, or select accurate cuts."
        )

    video_codec = media.video.codec_name
    audio_codec = media.audio.codec_name if media.audio else None
    if suffix == ".mp4":
        video_codecs = {"h264", "hevc", "av1", "mpeg4", "vp9"}
        audio_codecs = {"aac", "mp3", "ac3", "eac3", "alac"}
    elif suffix == ".mov":
        video_codecs = {
            "h264",
            "hevc",
            "av1",
            "mpeg4",
            "mjpeg",
            "prores",
            "vp9",
        }
        audio_codecs = {
            "aac",
            "mp3",
            "ac3",
            "eac3",
            "alac",
            "pcm_s16le",
            "pcm_s24le",
            "pcm_s32le",
        }
    else:  # Matroska is broad, but remain conservative about unusual/private codecs.
        video_codecs = {
            "h264",
            "hevc",
            "av1",
            "vp8",
            "vp9",
            "mpeg1video",
            "mpeg2video",
            "mpeg4",
            "mjpeg",
            "prores",
            "theora",
        }
        audio_codecs = {
            "aac",
            "mp2",
            "mp3",
            "ac3",
            "eac3",
            "alac",
            "flac",
            "opus",
            "vorbis",
            "pcm_s16le",
            "pcm_s24le",
            "pcm_s32le",
        }

    problems: list[str] = []
    if video_codec not in video_codecs:
        problems.append(f"video codec {video_codec!r}")
    if audio_codec is not None and audio_codec not in audio_codecs:
        problems.append(f"audio codec {audio_codec!r}")
    if problems:
        joined = " and ".join(problems)
        raise RenderError(
            f"Fast stream copy cannot safely mux {joined} into {suffix}. "
            "Use accurate cuts to transcode to H.264/AAC."
        )


def _encoder_is_listed(
    ffmpeg_path: str | os.PathLike[str], encoder: str, logger: logging.Logger
) -> bool:
    result = _run_process(
        [ffmpeg_path, "-hide_banner", "-encoders"],
        description="checking FFmpeg encoders",
        logger=logger,
        check=False,
    )
    if result.returncode != 0:
        return False
    return any(
        len(fields) >= 2 and fields[1] == encoder
        for fields in (line.split() for line in result.stdout.splitlines())
    )


def _nvenc_is_usable(
    ffmpeg_path: str | os.PathLike[str],
    logger: logging.Logger,
    *,
    width: int = 256,
    height: int = 256,
) -> bool:
    """Verify NVENC with a real encode, not merely an encoder-list check."""

    if not _encoder_is_listed(ffmpeg_path, "h264_nvenc", logger):
        logger.debug("This FFmpeg build does not list h264_nvenc.")
        return False
    # Test the source dimensions as well as the driver. New GPU generations can
    # reject unusually small/large frames even though the encoder initializes at
    # a conventional size.
    width = max(2, width - width % 2)
    height = max(2, height - height % 2)
    result = _run_process(
        [
            ffmpeg_path,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s={width}x{height}:r=30:d=1",
            "-frames:v",
            "1",
            "-an",
            "-c:v",
            "h264_nvenc",
            "-f",
            "null",
            "-",
        ],
        description="verifying NVIDIA NVENC",
        logger=logger,
        check=False,
    )
    if result.returncode != 0:
        detail = (result.stderr or "").strip().splitlines()
        if detail:
            logger.debug("NVENC verification failed: %s", detail[-1])
        return False
    return True


def _select_accurate_encoder(
    ffmpeg_path: str | os.PathLike[str],
    *,
    prefer_nvenc: bool,
    frame_width: int | None,
    frame_height: int | None,
    logger: logging.Logger,
) -> str:
    if prefer_nvenc and _nvenc_is_usable(
        ffmpeg_path,
        logger,
        width=frame_width or 256,
        height=frame_height or 256,
    ):
        logger.info("Verified h264_nvenc with a live encode; accurate rendering will use the NVIDIA GPU.")
        return "h264_nvenc"

    if prefer_nvenc:
        logger.warning(
            "NVENC was requested but a live h264_nvenc encode test failed. "
            "Falling back explicitly to CPU libx264; accurate rendering will be slower."
        )
    else:
        logger.info("NVENC preference is disabled; accurate rendering will use CPU libx264.")
    if not _encoder_is_listed(ffmpeg_path, "libx264", logger):
        raise RenderError(
            "FFmpeg cannot use h264_nvenc and does not provide the required CPU libx264 encoder."
        )
    return "libx264"


def _timestamp(value: float) -> str:
    # Fixed-point output avoids locale-dependent decimals and scientific notation.
    return f"{value:.6f}"


def _ffconcat_quote(value: str) -> str:
    # FFconcat uses shell-like single-quote escaping, independently of the host shell.
    return "'" + value.replace("'", "'\\''") + "'"


def _part_command(
    *,
    ffmpeg_path: str | os.PathLike[str],
    media: MediaInfo,
    interval: _Interval,
    destination: Path,
    encoder: str,
) -> list[str | os.PathLike[str]]:
    command: list[str | os.PathLike[str]] = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        _timestamp(interval.start),
        "-i",
        media.path,
        "-t",
        _timestamp(interval.duration),
        "-map",
        f"0:{media.video.index}",
    ]
    if media.audio is not None:
        command.extend(["-map", f"0:{media.audio.index}?"])
    command.extend(["-sn", "-dn", "-map_metadata", "-1", "-map_chapters", "-1"])

    if encoder == "copy":
        command.extend(["-c", "copy", "-avoid_negative_ts", "make_zero"])
        if destination.suffix.lower() in _MP4_SUFFIXES and media.video.codec_name == "hevc":
            command.extend(["-tag:v", "hvc1"])
    else:
        command.extend(
            [
                "-vf",
                "setpts=PTS-STARTPTS,scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p",
                "-c:v",
                encoder,
            ]
        )
        if encoder == "h264_nvenc":
            command.extend(["-preset", "p6", "-tune", "hq", "-rc", "vbr", "-cq", "19", "-b:v", "0"])
        else:
            command.extend(["-preset", "medium", "-crf", "18"])
        if media.audio is not None:
            command.extend(
                [
                    "-af",
                    "asetpts=PTS-STARTPTS,aresample=async=1:first_pts=0",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                ]
            )
        # Keep the encoder's negative DTS/edit-list handling intact. Applying
        # avoid_negative_ts here shifts PTS forward by the B-frame delay; doing
        # that independently per part creates visible gaps after concatenation.
        command.extend(["-max_muxing_queue_size", "4096"])

    if destination.suffix.lower() in _MP4_SUFFIXES:
        command.extend(["-movflags", "+faststart"])
    command.append(destination)
    return command


def _concat_command(
    *,
    ffmpeg_path: str | os.PathLike[str],
    manifest: Path,
    destination: Path,
    overwrite: bool,
) -> list[str | os.PathLike[str]]:
    command: list[str | os.PathLike[str]] = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y" if overwrite else "-n",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        manifest,
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-c",
        "copy",
    ]
    if destination.suffix.lower() in _MP4_SUFFIXES:
        command.extend(["-movflags", "+faststart"])
    command.append(destination)
    return command


def render_compilation(
    video: Path,
    output: Path,
    intervals: Sequence[object],
    *,
    accurate_cuts: bool,
    ffmpeg_path: str | os.PathLike[str] = "ffmpeg",
    ffprobe_path: str | os.PathLike[str] = "ffprobe",
    overwrite: bool = False,
    prefer_nvenc: bool = True,
    logger: logging.Logger | None = None,
) -> RenderResult:
    """Render ``intervals`` from ``video`` into one compilation.

    Fast mode remuxes packets without quality loss, but its starts are constrained
    by source keyframes and can precede the requested timestamps. Accurate mode
    performs frame-accurate seeks and produces consistent H.264/AAC segments,
    preferring NVENC only after a live hardware encode succeeds.
    """

    log = logger or _LOG
    started = time.perf_counter()
    video_path = Path(video).expanduser().resolve()
    output_path = Path(output).expanduser().resolve()
    if video_path == output_path:
        raise RenderError("The output path must be different from the source video path.")
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists (pass overwrite=True to replace it): {output_path}")
    if output_path.exists() and output_path.is_dir():
        raise RenderError(f"Output path is a directory: {output_path}")
    if output_path.suffix.lower() not in _SUPPORTED_SUFFIXES:
        raise RenderError("Compilation output must use a .mp4, .mov, or .mkv extension.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    media = probe_media(video_path, ffprobe_path=ffprobe_path, logger=log)
    clips = _normalise_intervals(
        intervals,
        media_duration=media.duration,
        frame_rate=media.video.frame_rate,
        logger=log,
    )
    if media.audio_stream_count > 1:
        log.info("The source has %d audio streams; rendering the default/first stream.", media.audio_stream_count)

    if accurate_cuts:
        mode = "accurate"
        encoder = _select_accurate_encoder(
            ffmpeg_path,
            prefer_nvenc=prefer_nvenc,
            frame_width=media.video.width,
            frame_height=media.video.height,
            logger=log,
        )
    else:
        mode = "fast-copy"
        encoder = "copy"
        _assert_stream_copy_compatible(media, output_path)
        log.warning(
            "Fast mode uses stream copy: clip starts are limited by source keyframes, "
            "so requested boundaries may not be frame-accurate. Use accurate cuts when exact timing matters."
        )

    requested_duration = sum(item.duration for item in clips)
    log.info(
        "Rendering %d clip(s), %.3f seconds requested, mode=%s, encoder=%s.",
        len(clips),
        requested_duration,
        mode,
        encoder,
    )

    temporary_prefix = f".{output_path.stem}-render-"
    with tempfile.TemporaryDirectory(prefix=temporary_prefix, dir=output_path.parent) as temporary_name:
        temporary = Path(temporary_name)
        part_suffix = output_path.suffix.lower()

        def _extract_clip(item: tuple[int, _Interval]) -> Path:
            index, interval = item
            part = temporary / f"part_{index:06d}{part_suffix}"
            log.info(
                "Extracting clip %d/%d (%.3f -> %.3f)...",
                index,
                len(clips),
                interval.start,
                interval.end,
            )
            _run_process(
                _part_command(
                    ffmpeg_path=ffmpeg_path,
                    media=media,
                    interval=interval,
                    destination=part,
                    encoder=encoder,
                ),
                description=f"extracting clip {index}/{len(clips)}",
                logger=log,
            )
            if not part.is_file() or part.stat().st_size == 0:
                raise RenderError(f"FFmpeg did not produce clip {index}: {part}")
            return part

        max_workers = min(8, max(2, (os.cpu_count() or 4)))
        if len(clips) == 1:
            parts = [_extract_clip((1, clips[0]))]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                parts = list(executor.map(_extract_clip, enumerate(clips, start=1)))

        manifest = temporary / "clips.ffconcat"
        manifest.write_text(
            # Relative names avoid FFmpeg treating a Windows drive letter as a URL
            # protocol; they resolve against this manifest's (possibly Unicode) path.
            "ffconcat version 1.0\n"
            + "".join(f"file {_ffconcat_quote(part.name)}\n" for part in parts),
            encoding="utf-8",
            newline="\n",
        )
        compiled = temporary / f"compilation{output_path.suffix.lower()}"
        _run_process(
            _concat_command(
                ffmpeg_path=ffmpeg_path,
                manifest=manifest,
                destination=compiled,
                overwrite=True,
            ),
            description="concatenating rendered clips",
            logger=log,
        )
        if not compiled.is_file() or compiled.stat().st_size == 0:
            raise RenderError("FFmpeg completed without producing a compilation file.")

        # Probe before the atomic move so a malformed result never replaces a good output.
        actual_duration = probe_media(compiled, ffprobe_path=ffprobe_path, logger=log).duration
        duration_delta = actual_duration - requested_duration
        if mode == "fast-copy" and abs(duration_delta) > 0.1:
            log.warning(
                "Stream-copy keyframe preroll changed the requested %.3fs compilation "
                "to %.3fs (%+.3fs). Use accurate cuts for exact boundaries.",
                requested_duration,
                actual_duration,
                duration_delta,
            )
        if output_path.exists() and not overwrite:
            raise FileExistsError(f"Output appeared during rendering and was not replaced: {output_path}")
        os.replace(compiled, output_path)

    elapsed = time.perf_counter() - started
    log.info("Compilation written to %s (%.3fs in %.3fs).", output_path, actual_duration, elapsed)
    return RenderResult(
        output=output_path,
        mode=mode,
        encoder=encoder,
        duration=actual_duration,
        requested_duration=requested_duration,
        elapsed=elapsed,
        interval_count=len(clips),
    )


__all__ = [
    "MediaInfo",
    "RenderError",
    "RenderInterrupted",
    "RenderResult",
    "StreamInfo",
    "probe_media",
    "render_compilation",
]
