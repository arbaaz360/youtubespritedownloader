"""Command-line interface for Person Video Extractor."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import sys
from typing import Sequence

from .cache import load_scan_result
from .render import RenderError, render_compilation
from .temporal import DEFAULT_CLEAVAGE_THRESHOLD
from .scanner import ScanOptions, ScanRunError, scan_video
from .types import ScanResult


VERSION = "1.0.0"
COMMANDS = {"all", "scan", "render"}


class FriendlyArgumentParser(argparse.ArgumentParser):
    """Argument parser that emits errors suitable for a long-running CLI."""

    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        self.exit(2, f"error: {message}\n")


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _nonnegative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return parsed


def _threshold(value: str) -> float:
    parsed = float(value)
    if not -1.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("cosine similarity must be between -1 and 1")
    return parsed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _add_scan_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--video", type=Path, required=True, help="source video path")
    parser.add_argument(
        "--target",
        type=str,
        action="append",
        required=False,
        help="target person with images, format: Name=image1.jpg,image2.jpg. Can be specified multiple times.",
    )
    parser.add_argument(
        "--logic",
        type=str,
        help="logic expression for target combinations, e.g., 'Ankita AND Vicky'. Default is OR across all targets.",
    )
    parser.add_argument(
        "--matches-json",
        type=Path,
        help="result JSON path (default: beside the output or current directory)",
    )
    parser.add_argument(
        "--scan-fps",
        type=_positive_float,
        default=2.0,
        help="coarse samples per video second (default: 2)",
    )
    parser.add_argument(
        "--refine-fps",
        type=_positive_float,
        default=10.0,
        help="samples per second only around coarse hits (default: 10)",
    )
    parser.add_argument(
        "--threshold",
        type=_threshold,
        default=0.45,
        help=(
            "minimum ArcFace cosine similarity; higher is stricter and lower is "
            "more permissive (default: 0.45; tune with debug frames)"
        ),
    )
    parser.add_argument(
        "--pre-padding",
        type=_nonnegative_float,
        default=1.0,
        help="seconds retained before each appearance (default: 1)",
    )
    parser.add_argument(
        "--post-padding",
        type=_nonnegative_float,
        default=1.0,
        help="seconds retained after each appearance (default: 1)",
    )
    parser.add_argument(
        "--merge-gap",
        type=_nonnegative_float,
        default=2.0,
        help="merge padded intervals separated by at most this many seconds (default: 2)",
    )
    parser.add_argument(
        "--miss-timeout",
        type=_nonnegative_float,
        default=1.5,
        help="keep an appearance alive across brief missed face samples (default: 1.5)",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="inference device; 'cuda' fails instead of silently using CPU (default: auto)",
    )
    parser.add_argument(
        "--hw-decode",
        choices=("none", "auto", "cuda"),
        default="cuda",
        help=(
            "FFmpeg hardware decode mode (default: cuda; GPU inference remains active). "
            "Use cuda only after confirming the input codec is supported"
        ),
    )
    parser.add_argument(
        "--min-face-size",
        type=_positive_int,
        default=40,
        metavar="PIXELS",
        help="ignore faces whose shorter side is smaller than this (default: 40)",
    )
    parser.add_argument(
        "--require-cleavage",
        action="store_true",
        help="require visible female cleavage (can be used with or without targets)",
    )
    parser.add_argument(
        "--cleavage-threshold",
        type=float,
        default=DEFAULT_CLEAVAGE_THRESHOLD,
        metavar="VALUE",
        help=(
            "accept score in [0,1] for the cleavage cascade (default: "
            f"{DEFAULT_CLEAVAGE_THRESHOLD}). Applied when intervals are built, so "
            "changing it re-derives ranges from the cache without re-running detection"
        ),
    )
    parser.add_argument(
        "--cleavage-head",
        type=Path,
        default=_default_cleavage_head(),
        metavar="FILE",
        help="trained classifier head JSON (default: models/cleavage_head.json if present)",
    )
    parser.add_argument(
        "--cleavage-clip-model",
        type=Path,
        metavar="FILE",
        help="CLIP image-encoder ONNX path (default: download/cache from HuggingFace)",
    )
    parser.add_argument(
        "--cleavage-proposal-model",
        choices=("320n", "640m"),
        default="640m",
        help="NudeNet model used for chest localisation only (default: 640m; 320n is ~4x faster)",
    )
    parser.add_argument(
        "--cleavage-proposal-path",
        type=Path,
        metavar="FILE",
        help="explicit NudeNet ONNX path (default: download/cache from HuggingFace)",
    )
    parser.add_argument(
        "--cleavage-require-face",
        action="store_true",
        help="only score chests with an attached female face (fewer false positives, lower recall)",
    )
    parser.add_argument(
        "--no-cleavage-dedupe",
        dest="cleavage_dedupe",
        action="store_false",
        help="score every sample even when consecutive frames are near-identical",
    )
    parser.set_defaults(cleavage_dedupe=True)
    parser.add_argument(
        "--cleavage-use-llm",
        action="store_true",
        help="score cleavage using a Vision LLM instead of the local CLIP model",
    )
    parser.add_argument(
        "--cleavage-llm-endpoint",
        type=str,
        default="http://host.docker.internal:1234/v1/chat/completions",
        help="API endpoint for the Vision LLM (default: http://host.docker.internal:1234/v1/chat/completions)",
    )
    parser.add_argument(
        "--max-size",
        type=_positive_int,
        default=720,
        help="downscale video to this max dimension in FFmpeg before AI processing to save memory and CPU (default: 720)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="intermediate cache directory (default: .person-extractor-cache near JSON)",
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path(os.environ.get("PVE_MODEL_ROOT", "/models")),
        help="InsightFace/Immich model cache root (default: PVE_MODEL_ROOT or /models)",
    )

    parser.add_argument(
        "--debug",
        type=Path,
        nargs="?",
        const=Path("debug"),
        metavar="DIR",
        help="save a capped set of annotated near-threshold frames",
    )
    parser.add_argument(
        "--force-rescan",
        action="store_true",
        help=(
            "start a new pass after a completed result; resume a newer compatible "
            "checkpoint if that forced pass was interrupted"
        ),
    )



def _default_cleavage_head() -> Path | None:
    """Use a trained head automatically when one has been produced.

    Keeps the common case flag-free while leaving the path overridable.
    """

    for candidate in (
        Path(os.environ.get("PVE_CLEAVAGE_HEAD", "")) if os.environ.get("PVE_CLEAVAGE_HEAD") else None,
        Path("models/cleavage_head.json"),
        Path(__file__).resolve().parent.parent / "models" / "cleavage_head.json",
    ):
        if candidate is not None and candidate.exists():
            return candidate
    return None


def _add_render_arguments(parser: argparse.ArgumentParser, *, include_video: bool) -> None:
    if include_video:
        parser.add_argument(
            "--video",
            type=Path,
            help="override the video path recorded in matches JSON",
        )
    parser.add_argument("--output", type=Path, required=True, help="compilation video path")
    cut_group = parser.add_mutually_exclusive_group()
    cut_group.add_argument(
        "--accurate-cuts",
        dest="accurate_cuts",
        action="store_true",
        default=True,
        help="frame-accurate re-encode using verified NVENC (default)",
    )
    cut_group.add_argument(
        "--fast-cuts",
        dest="accurate_cuts",
        action="store_false",
        help="quality-lossless stream copy; starts can include substantial keyframe preroll",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="replace an existing output file"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = FriendlyArgumentParser(
        prog="find_person.py",
        description=(
            "Find a reference person in a long video, persist timestamped ArcFace "
            "similarities, and render a compilation locally."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    all_parser = subparsers.add_parser(
        "all", help="scan and then render (also the default when no command is written)"
    )
    _add_scan_arguments(all_parser)
    _add_render_arguments(all_parser, include_video=False)

    scan_parser = subparsers.add_parser("scan", help="run recognition and write matches JSON")
    _add_scan_arguments(scan_parser)

    render_parser = subparsers.add_parser(
        "render", help="render from saved matches without running recognition"
    )
    render_parser.add_argument(
        "--matches-json", type=Path, required=True, help="saved scan result JSON"
    )
    render_parser.add_argument(
        "--logic",
        type=str,
        help="logic expression for target combinations, e.g., 'Ankita AND Vicky'. Overrides scan logic if provided.",
    )
    _add_render_arguments(render_parser, include_video=True)
    return parser


def _normalise_argv(argv: Sequence[str]) -> list[str]:
    values = list(argv)
    if not values:
        return ["all", "--help"]
    if values[0] in ("-h", "--help"):
        return ["all", *values]
    if values[0] == "--version" or values[0] in COMMANDS:
        return values
    return ["all", *values]


def _configure_logging(debug: bool) -> logging.Logger:
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.INFO,
        format="%(levelname)s: %(message)s",
        stream=sys.stderr,
        force=True,
    )
    logging.getLogger("PIL").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    return logging.getLogger("person_extractor")


def _matches_path(args: argparse.Namespace) -> Path:
    if args.matches_json:
        return args.matches_json
    if getattr(args, "output", None):
        return args.output.with_suffix(".matches.json")
    return Path.cwd() / f"{args.video.stem}.matches.json"


def _path_token(path: Path) -> str:
    return str(path.expanduser().resolve(strict=False)).replace("\\", "/").casefold()


def _path_is_at_or_below(path: Path, possible_file: Path) -> bool:
    child = _path_token(path).rstrip("/")
    parent = _path_token(possible_file).rstrip("/")
    return child == parent or child.startswith(parent + "/")


def _preflight_all(args: argparse.Namespace) -> None:
    """Reject destructive/late render failures before a long recognition pass."""

    output = Path(args.output)
    matches = _matches_path(args)
    if output.suffix.casefold() not in {".mp4", ".mov", ".mkv"}:
        raise ValueError("compilation output must use a .mp4, .mov, or .mkv extension")
    if output.exists() and output.is_dir():
        raise ValueError(f"output path is a directory: {output}")
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"output already exists (pass --overwrite): {output}")

    targets = {}
    if args.target:
        for t_str in args.target:
            if "=" in t_str:
                paths_str = t_str.split("=", 1)[1]
                for p in paths_str.split(","):
                    targets.setdefault("refs", []).append(Path(p.strip()))
            else:
                targets.setdefault("refs", []).append(Path(t_str.strip()))
    protected = [Path(args.video), *targets.get("refs", []), matches]
    for path in protected:
        if _path_is_at_or_below(output, path) or _path_is_at_or_below(path, output):
            raise ValueError(
                "output must not overwrite or contain the video, a reference, "
                f"or matches JSON: {path}"
            )
    for directory in (args.cache_dir, args.debug):
        if directory is not None and _path_is_at_or_below(Path(directory), output):
            raise ValueError(
                f"directory path must not be nested beneath the output video: {directory}"
            )


def _run_scan(args: argparse.Namespace, logger: logging.Logger) -> ScanResult:
    matches_path = _matches_path(args)
    cache_dir = args.cache_dir or matches_path.parent / ".person-extractor-cache"
    targets = {}
    if args.target:
        for t_str in args.target:
            if "=" in t_str:
                name, paths_str = t_str.split("=", 1)
                targets[name.strip()] = tuple(Path(p.strip()) for p in paths_str.split(","))
            else:
                targets[f"Target{len(targets)+1}"] = tuple(Path(p.strip()) for p in t_str.split(","))
    if not targets and not getattr(args, "require_cleavage", False):
        raise ValueError("Must provide either --target or --require-cleavage")

    options = ScanOptions(
        video=args.video,
        targets=targets,
        matches_json=matches_path,
        cache_dir=cache_dir,
        model_root=args.model_root,
        logic=getattr(args, "logic", None),
        scan_fps=args.scan_fps,
        refine_fps=args.refine_fps,
        threshold=args.threshold,
        pre_padding=args.pre_padding,
        post_padding=args.post_padding,
        merge_gap=args.merge_gap,
        miss_timeout=args.miss_timeout,
        device=args.device,
        hardware_decode=args.hw_decode,
        min_face_pixels=args.min_face_size,
        debug_dir=args.debug,
        force_rescan=args.force_rescan,
        max_size=getattr(args, "max_size", None),
        require_cleavage=getattr(args, "require_cleavage", False),
        cleavage_threshold=getattr(args, "cleavage_threshold", DEFAULT_CLEAVAGE_THRESHOLD),
        cleavage_head=getattr(args, "cleavage_head", None),
        cleavage_clip_model=getattr(args, "cleavage_clip_model", None),
        cleavage_proposal_model=getattr(args, "cleavage_proposal_model", "640m"),
        cleavage_proposal_path=getattr(args, "cleavage_proposal_path", None),
        cleavage_require_face=getattr(args, "cleavage_require_face", False),
        cleavage_dedupe=getattr(args, "cleavage_dedupe", True),
        cleavage_use_llm=getattr(args, "cleavage_use_llm", False),
        cleavage_llm_endpoint=getattr(args, "cleavage_llm_endpoint", "http://host.docker.internal:1234/v1/chat/completions"),
    )
    return scan_video(options, logger=logger)


def _run_render(
    args: argparse.Namespace, result: ScanResult, logger: logging.Logger
) -> None:
    logic = getattr(args, "logic", None) or result.settings.get("logic")
    from .temporal import rebuild_scan_result
    result = rebuild_scan_result(
        result,
        logic=logic,
        miss_timeout=result.settings.get("miss_timeout", 1.5),
        pre_padding=result.settings.get("pre_padding", 1.0),
        post_padding=result.settings.get("post_padding", 1.0),
        merge_gap=result.settings.get("merge_gap", 2.0),
        require_cleavage=getattr(args, "require_cleavage", False)
        or result.settings.get("require_cleavage", False),
        # A render-only invocation can re-threshold a cached scan, because the
        # raw score travels in the matches document.
        cleavage_threshold=(
            getattr(args, "cleavage_threshold", None)
            if getattr(args, "cleavage_threshold", None) is not None
            else result.settings.get("cleavage_threshold", DEFAULT_CLEAVAGE_THRESHOLD)
        ),
    )

    video = Path(args.video) if getattr(args, "video", None) else Path(result.video)
    if not result.intervals:
        logger.warning(
            "matches JSON contains no target intervals; no compilation was created"
        )
        return
    report = render_compilation(
        video,
        args.output,
        result.intervals,
        accurate_cuts=args.accurate_cuts,
        ffmpeg_path=os.environ.get("PVE_FFMPEG", "ffmpeg"),
        ffprobe_path=os.environ.get("PVE_FFPROBE", "ffprobe"),
        overwrite=args.overwrite,
        logger=logger,
    )
    logger.info(
        "Render complete: %s | mode=%s | encoder=%s | requested %.1fs, actual %.1fs in %.1fs",
        args.output,
        report.mode,
        report.encoder,
        report.requested_duration,
        report.output_duration,
        report.elapsed_seconds,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(_normalise_argv(sys.argv[1:] if argv is None else argv))
    logger = _configure_logging(bool(getattr(args, "debug", False)))
    try:
        if args.command == "scan":
            _run_scan(args, logger)
        elif args.command == "all":
            _preflight_all(args)
            result = _run_scan(args, logger)
            _run_render(args, result, logger)
        elif args.command == "render":
            result = load_scan_result(args.matches_json)
            _run_render(args, result, logger)
        else:  # pragma: no cover - argparse guarantees this branch is unreachable
            raise AssertionError(f"unknown command: {args.command}")
        return 0
    except KeyboardInterrupt:
        logger.warning("Cancelled; child FFmpeg processes were stopped.")
        return 130
    except (
        ScanRunError,
        RenderError,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        OverflowError,
        RuntimeError,
    ) as exc:
        logger.error("%s", exc)
        return 2


__all__ = ["build_parser", "main"]
