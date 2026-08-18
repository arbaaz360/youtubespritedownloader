"""Deterministic fingerprints and crash-safe cache persistence.

Video fingerprints combine path metadata with sampled content hashes so a
multi-hour input need not be read in full.  Reference images are small and are
always content-hashed completely.  Recognition cache identities intentionally
ignore interval-only padding and merge settings.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import tempfile
from typing import Any, Mapping, Sequence, TYPE_CHECKING
import zipfile

from .types import ScanResult

if TYPE_CHECKING:
    import numpy as np


FINGERPRINT_SCHEMA = "person-video-extractor.file-fingerprint"
FINGERPRINT_VERSION = 1
SCAN_IDENTITY_SCHEMA = "person-video-extractor.scan-identity"
SCAN_IDENTITY_VERSION = 2

DEFAULT_HASH_CHUNK_SIZE = 1024 * 1024

# These values change interval construction or rendering, never recognition.
# Spellings are normalised (case-folded and '-' changed to '_') before lookup.
_NON_RECOGNITION_SETTING_KEYS = frozenset(
    {
        "pre_padding",
        "post_padding",
        "merge_gap",
        # The cleavage accept threshold is applied when intervals are built, so
        # sweeping it must hit the recognition cache rather than force a rescan.
        "cleavage_threshold",
        "output",
        "output_path",
        "matches_json",
        "cache_dir",
        "accurate_cuts",
        "render_mode",
    }
)


def _normalised_key(key: str) -> str:
    return key.strip().casefold().replace("-", "_")


def recognition_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Return settings that can affect the expensive recognition pass.

    Post-processing keys are removed at every nesting level.  This makes a
    cache hit independent of whether configuration is represented as a flat
    CLI dictionary or grouped under a ``temporal`` section.
    """

    filtered: dict[str, Any] = {}
    for key, value in settings.items():
        if not isinstance(key, str):
            raise TypeError("setting keys must be strings")
        if _normalised_key(key) in _NON_RECOGNITION_SETTING_KEYS:
            continue
        if isinstance(value, Mapping):
            nested = recognition_settings(value)
            # A section containing only temporal/render settings should not
            # leave an empty marker that changes the recognition identity.
            if nested:
                filtered[key] = nested
        elif isinstance(value, tuple):
            filtered[key] = list(value)
        else:
            filtered[key] = value
    return filtered


def _json_value(value: Any) -> Any:
    """Normalise common typed values into strict JSON-compatible data."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("identity/JSON values must not contain NaN or infinity")
        return value
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("JSON object keys must be strings")
            result[key] = _json_value(item)
        return result
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return _json_value(to_dict())
    # NumPy scalars expose item(); importing NumPy just to detect them would
    # make fingerprint-only operations needlessly depend on it.
    item_method = getattr(value, "item", None)
    if callable(item_method):
        scalar = item_method()
        if scalar is not value:
            return _json_value(scalar)
    raise TypeError(f"value of type {type(value).__name__} is not JSON serialisable")


def canonical_json_bytes(value: Any) -> bytes:
    """Encode strict JSON with stable ordering and no platform whitespace."""

    return json.dumps(
        _json_value(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def content_identity(value: Any, *, namespace: str = "") -> str:
    """Return a deterministic SHA-256 identity for JSON-shaped content."""

    digest = hashlib.sha256()
    digest.update(namespace.encode("utf-8"))
    digest.update(b"\0")
    digest.update(canonical_json_bytes(value))
    return digest.hexdigest()


def _full_file_hash(path: Path, chunk_size: int) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def _sampled_file_hash(
    path: Path, size: int, chunk_size: int
) -> tuple[str, tuple[int, ...]]:
    """Hash first/middle/last blocks, including offsets to avoid ambiguity."""

    offsets = tuple(
        sorted(
            {
                0,
                max(0, (size - chunk_size) // 2),
                max(0, size - chunk_size),
            }
        )
    )
    digest = hashlib.sha256()
    digest.update(b"sampled-file-sha256-v1\0")
    digest.update(struct.pack(">Q", size))
    with path.open("rb") as stream:
        for offset in offsets:
            stream.seek(offset)
            block = stream.read(min(chunk_size, size - offset))
            digest.update(struct.pack(">QQ", offset, len(block)))
            digest.update(block)
    return digest.hexdigest(), offsets


def fingerprint_file(
    path: str | os.PathLike[str],
    *,
    full_content: bool = False,
    chunk_size: int = DEFAULT_HASH_CHUNK_SIZE,
) -> dict[str, Any]:
    """Fingerprint a file using resolved path, metadata, and content bytes.

    ``full_content=False`` samples the first, middle, and last chunks for large
    files.  Files no larger than three chunks are hashed completely anyway.
    A metadata change during hashing raises rather than caching a torn view.
    """

    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    resolved = Path(path).expanduser().resolve(strict=True)
    before = resolved.stat()
    if not resolved.is_file():
        raise ValueError(f"not a regular file: {resolved}")

    result: dict[str, Any] = {
        "schema": FINGERPRINT_SCHEMA,
        "schema_version": FINGERPRINT_VERSION,
        "path": os.path.normcase(str(resolved)),
        "size": before.st_size,
        "mtime_ns": before.st_mtime_ns,
    }
    if full_content or before.st_size <= chunk_size * 3:
        result["hash_kind"] = "content"
        result["content_sha256"] = _full_file_hash(resolved, chunk_size)
    else:
        digest, offsets = _sampled_file_hash(resolved, before.st_size, chunk_size)
        result.update(
            {
                "hash_kind": "sampled",
                "partial_sha256": digest,
                "sample_bytes": chunk_size,
                "sample_offsets": list(offsets),
            }
        )

    after = resolved.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"file changed while it was being fingerprinted: {resolved}")
    return result


def fingerprint_video(
    path: str | os.PathLike[str],
    *,
    chunk_size: int = DEFAULT_HASH_CHUNK_SIZE,
) -> dict[str, Any]:
    """Fingerprint a potentially large video using sampled content."""

    return fingerprint_file(path, full_content=False, chunk_size=chunk_size)


def fingerprint_reference(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Fingerprint an entire reference image (never just a sample)."""

    return fingerprint_file(path, full_content=True)


def fingerprint_references(
    paths: Sequence[str | os.PathLike[str]],
) -> tuple[dict[str, Any], ...]:
    """Return full-content fingerprints for every target reference file."""

    if not paths:
        raise ValueError("at least one reference path is required")
    return tuple(fingerprint_reference(path) for path in paths)


def scan_identity(
    video_fingerprint: Mapping[str, Any],
    reference_fingerprints: Sequence[Mapping[str, Any]] | Mapping[str, Sequence[Mapping[str, Any]]],
    settings: Mapping[str, Any],
    *,
    model: str | None = None,
) -> str:
    """Build the recognition cache key, excluding temporal/render-only knobs."""

    if not reference_fingerprints:
        reference_fingerprints = {}
        
    if isinstance(reference_fingerprints, Mapping):
        references = {}
        for target, fps in reference_fingerprints.items():
            sorted_fps = sorted(
                (_identity_value(fingerprint) for fingerprint in fps),
                key=canonical_json_bytes,
            )
            references[target] = sorted_fps
    else:
        references = sorted(  # type: ignore[assignment]
            (_identity_value(fingerprint) for fingerprint in reference_fingerprints),
            key=canonical_json_bytes,
        )

    payload = {
        "schema": SCAN_IDENTITY_SCHEMA,
        "schema_version": SCAN_IDENTITY_VERSION,
        "video": _identity_value(video_fingerprint),
        "references": references,
        "settings": _identity_value(recognition_settings(settings)),
        "model": model,
    }
    return content_identity(payload, namespace=SCAN_IDENTITY_SCHEMA)


def _identity_value(value: Any) -> Any:
    """Remove location-only fields while preserving fingerprint metadata.

    Docker can expose the same host file as ``/work/...`` or ``/host/pathN/...``.
    Paths remain in saved metadata but must not make identical content miss the
    recognition cache.
    """

    normalised = _json_value(value)
    if isinstance(normalised, dict):
        return {
            key: _identity_value(item)
            for key, item in normalised.items()
            if _normalised_key(key) != "path"
        }
    if isinstance(normalised, list):
        return [_identity_value(item) for item in normalised]
    return normalised


def scan_identity_from_files(
    video: str | os.PathLike[str],
    references: Sequence[str | os.PathLike[str]] | Mapping[str, Sequence[str | os.PathLike[str]]],
    settings: Mapping[str, Any],
    *,
    model: str | None = None,
    chunk_size: int = DEFAULT_HASH_CHUNK_SIZE,
) -> tuple[str, dict[str, Any], Any]:
    """Fingerprint input files and return ``(identity, video_fp, ref_fps)``."""

    video_fp = fingerprint_video(video, chunk_size=chunk_size)
    
    if isinstance(references, Mapping):
        reference_fps = {k: fingerprint_references(v) for k, v in references.items()}
    else:
        reference_fps = fingerprint_references(references)  # type: ignore[assignment]
        
    identity = scan_identity(video_fp, reference_fps, settings, model=model)
    return identity, video_fp, reference_fps


def _prepare_target(path: str | os.PathLike[str]) -> Path:
    target = Path(path)
    if not target.name:
        raise ValueError("output path must include a filename")
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _replace_temp(temp_path: Path, target: Path) -> None:
    """Replace target from the same directory, then best-effort sync metadata."""

    os.replace(temp_path, target)
    if os.name != "nt":
        directory_fd: int | None = None
        try:
            directory_fd = os.open(target.parent, os.O_RDONLY)
            os.fsync(directory_fd)
        finally:
            if directory_fd is not None:
                os.close(directory_fd)


def atomic_write_json(path: str | os.PathLike[str], value: Any) -> Path:
    """Atomically write deterministic, human-readable UTF-8 JSON."""

    target = _prepare_target(path)
    payload = _json_value(value)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temp_path = Path(stream.name)
            json.dump(
                payload,
                stream,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                indent=2,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        _replace_temp(temp_path, target)
        temp_path = None
        return target
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink()
            except FileNotFoundError:
                pass


def read_json(path: str | os.PathLike[str]) -> Any:
    """Read strict UTF-8 JSON from disk."""

    def reject_non_finite(token: str) -> Any:
        raise ValueError(f"invalid non-finite JSON number: {token}")

    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream, parse_constant=reject_non_finite)


# ``load_json`` is the conventional counterpart name used by the CLI.
load_json = read_json


def atomic_write_npz(
    path: str | os.PathLike[str],
    arrays: Mapping[str, Any] | None = None,
    **named_arrays: Any,
) -> Path:
    """Atomically save named NumPy arrays in a compressed ``.npz`` archive."""

    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - exercised without NumPy only
        raise RuntimeError("NumPy is required to write an NPZ cache") from exc

    values = dict(arrays or {})
    overlap = values.keys() & named_arrays.keys()
    if overlap:
        raise ValueError(f"duplicate NPZ array names: {sorted(overlap)!r}")
    values.update(named_arrays)
    # if not values:
    #     raise ValueError("at least one array is required")
    converted: dict[str, "np.ndarray[Any, Any]"] = {}
    for name, value in sorted(values.items()):
        if not isinstance(name, str) or not name:
            raise ValueError("NPZ array names must be non-empty strings")
        array = np.asarray(value)
        if array.dtype.hasobject:
            raise TypeError(f"NPZ array {name!r} has unsafe object dtype")
        converted[name] = array

    target = _prepare_target(path)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".npz",
            delete=False,
        ) as stream:
            temp_path = Path(stream.name)
            if not converted:
                converted["__dummy__"] = np.zeros(1, dtype=np.uint8)
            np.savez_compressed(stream, **converted)
            stream.flush()
            os.fsync(stream.fileno())
        _replace_temp(temp_path, target)
        temp_path = None
        return target
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink()
            except FileNotFoundError:
                pass


def read_npz(path: str | os.PathLike[str]) -> dict[str, "np.ndarray[Any, Any]"]:
    """Load an NPZ cache without allowing pickled Python objects."""

    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - exercised without NumPy only
        raise RuntimeError("NumPy is required to read an NPZ cache") from exc
    with np.load(Path(path), allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


def write_scan_result(path: str | os.PathLike[str], result: ScanResult) -> Path:
    """Atomically persist a versioned matches document."""

    if not isinstance(result, ScanResult):
        raise TypeError("result must be a ScanResult")
    return atomic_write_json(path, result.to_dict())


def load_scan_result(path: str | os.PathLike[str]) -> ScanResult:
    """Read and schema-check a matches document."""

    value = read_json(path)
    if not isinstance(value, Mapping):
        raise ValueError("matches JSON root must be an object")
    return ScanResult.from_dict(value)


_SAFE_CACHE_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")


class CacheStore:
    """Small filesystem cache keyed by a scan identity.

    Each key gets its own directory containing ``scan.json`` and optional
    ``arrays.npz``.  Directories are created lazily by write operations.
    """

    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root)

    @staticmethod
    def _validate_key(key: str) -> str:
        if not isinstance(key, str) or _SAFE_CACHE_KEY.fullmatch(key) is None:
            raise ValueError("cache key contains unsafe characters")
        if key in {".", ".."}:
            raise ValueError("invalid cache key")
        return key

    def directory(self, key: str) -> Path:
        return self.root / self._validate_key(key)

    def result_path(self, key: str) -> Path:
        return self.directory(key) / "scan.json"

    def arrays_path(self, key: str) -> Path:
        return self.directory(key) / "arrays.npz"

    def has_result(self, key: str) -> bool:
        return self.result_path(key).is_file()

    def save_result(self, key: str, result: ScanResult) -> Path:
        return write_scan_result(self.result_path(key), result)

    def load_result(self, key: str) -> ScanResult | None:
        path = self.result_path(key)
        if not path.is_file():
            return None
        result = load_scan_result(path)
        if result.scan_identity is not None and result.scan_identity != key:
            raise ValueError("cached result scan_identity does not match cache key")
        return result

    def save_arrays(
        self, key: str, arrays: Mapping[str, Any] | None = None, **named: Any
    ) -> Path:
        return atomic_write_npz(self.arrays_path(key), arrays, **named)

    def load_arrays(self, key: str) -> dict[str, "np.ndarray[Any, Any]"] | None:
        path = self.arrays_path(key)
        if not path.is_file():
            return None
        try:
            return read_npz(path)
        except (OSError, ValueError, TypeError, KeyError, EOFError, zipfile.BadZipFile):
            # Embedding arrays are an expendable acceleration cache. A damaged
            # archive must trigger reference re-embedding, never abort a scan.
            return None


# Friendly matches-file aliases for callers that do not otherwise use caching.
write_matches_json = write_scan_result
read_matches_json = load_scan_result
