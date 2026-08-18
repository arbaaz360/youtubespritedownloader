"""Typed, versioned data structures shared by the extractor.

The raw :class:`Observation` sequence is deliberately separate from the
derived :class:`Interval` sequence.  Temporal settings can therefore be
changed and intervals rebuilt without running face recognition again.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, ClassVar, Mapping, Sequence


MATCHES_SCHEMA: str = "person-video-extractor.matches"
"""Stable identifier written to every matches JSON document."""

MATCHES_SCHEMA_VERSION: int = 2
"""Current matches document version."""

JsonObject = dict[str, Any]


def _finite_number(value: Any, field_name: str) -> float:
    """Return *value* as a finite float or raise a useful error."""

    if isinstance(value, bool):
        raise TypeError(f"{field_name} must be a number, not bool")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{field_name} must be a number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite")
    return number


def _optional_number(value: Any, field_name: str) -> float | None:
    return None if value is None else _finite_number(value, field_name)


def _copy_json_object(value: Mapping[str, Any] | None) -> JsonObject:
    """Make a JSON-shaped defensive copy without accepting exotic keys."""

    if value is None:
        return {}
    copied: JsonObject = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise TypeError("metadata keys must be strings")
        if isinstance(item, Mapping):
            copied[key] = _copy_json_object(item)
        elif isinstance(item, (list, tuple)):
            copied[key] = [
                _copy_json_object(entry) if isinstance(entry, Mapping) else entry
                for entry in item
            ]
        else:
            copied[key] = item
    return copied


@dataclass(frozen=True, slots=True)
class Observation:
    """Recognition result for one sampled video frame.

    ``similarities`` is a dictionary mapping target names to their best cosine similarity.
    ``matches`` is a dictionary mapping target names to their boolean match status.
    ``best_bbox`` and ``best_detection_score`` describe the face that produced the highest
    overall score, not necessarily every face in the frame.
    """

    timestamp: float
    matches: dict[str, bool] = field(default_factory=dict)
    similarities: dict[str, float] = field(default_factory=dict)
    best_bbox: tuple[float, float, float, float] | None = None
    best_detection_score: float | None = None
    phase: str = "coarse"
    cleavage: bool = False
    # Continuous cleavage evidence in [0, 1]. Stored raw so the accept
    # threshold can be swept against a cached scan without re-running any
    # inference. ``cleavage`` is kept only for backward compatibility with v2
    # documents and is derived from this value when it is present.
    cleavage_score: float | None = None
    cleavage_prominence: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        timestamp = _finite_number(self.timestamp, "timestamp")
        if timestamp < 0:
            raise ValueError("timestamp must be non-negative")
        
        matches = {str(k): bool(v) for k, v in self.matches.items()}
        similarities = {str(k): _finite_number(v, f"similarities[{k}]") for k, v in self.similarities.items()}

        for target, is_match in matches.items():
            if is_match and target not in similarities:
                raise ValueError(f"a matching observation needs a similarity score for {target}")

        detection_score = _optional_number(
            self.best_detection_score, "best_detection_score"
        )
        if not isinstance(self.phase, str) or not self.phase.strip():
            raise ValueError("phase must be a non-empty string")

        bbox: tuple[float, float, float, float] | None = None
        if self.best_bbox is not None:
            if len(self.best_bbox) != 4:
                raise ValueError("best_bbox must contain x1, y1, x2, y2")
            values = tuple(
                _finite_number(value, f"best_bbox[{index}]")
                for index, value in enumerate(self.best_bbox)
            )
            bbox = (values[0], values[1], values[2], values[3])
            if bbox[2] < bbox[0] or bbox[3] < bbox[1]:
                raise ValueError("best_bbox must satisfy x2 >= x1 and y2 >= y1")

        object.__setattr__(self, "timestamp", timestamp)
        object.__setattr__(self, "matches", matches)
        object.__setattr__(self, "similarities", similarities)
        object.__setattr__(self, "best_detection_score", detection_score)
        object.__setattr__(self, "best_bbox", bbox)
        object.__setattr__(self, "phase", self.phase.strip())
        object.__setattr__(self, "cleavage", bool(self.cleavage))
        if self.cleavage_score is not None:
            score = _finite_number(self.cleavage_score, "cleavage_score")
            if not 0.0 <= score <= 1.0:
                raise ValueError("cleavage_score must be between 0 and 1")
            object.__setattr__(self, "cleavage_score", score)
        if self.cleavage_prominence is not None:
            object.__setattr__(self, "cleavage_prominence", _copy_json_object(self.cleavage_prominence))

    @property
    def det_score(self) -> float | None:
        """Short alias used by InsightFace face objects."""
        return self.best_detection_score

    def to_dict(self) -> JsonObject:
        """Convert to the stable JSON representation."""
        return {
            "timestamp": self.timestamp,
            "matches": self.matches,
            "similarities": self.similarities,
            "best_bbox": list(self.best_bbox) if self.best_bbox is not None else None,
            "best_detection_score": self.best_detection_score,
            "phase": self.phase,
            "cleavage": self.cleavage,
            "cleavage_score": self.cleavage_score,
            "cleavage_prominence": self.cleavage_prominence,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Observation":
        """Parse an observation, accepting legacy v1 structures."""
        bbox = data.get("best_bbox")
        
        if "matches" in data:
            matches = data["matches"]
            similarities = data.get("similarities", {})
        else:
            # Legacy v1 format fallback
            match_value = data.get("match", data.get("matched"))
            if match_value is None:
                raise ValueError("observation is missing 'matches' or 'match'")
            matches = {"target": match_value}
            sim = data.get("max_similarity")
            similarities = {"target": sim} if sim is not None else {}

        return cls(
            timestamp=data["timestamp"],
            matches=matches,
            similarities=similarities,
            best_bbox=None if bbox is None else tuple(bbox),  # type: ignore[arg-type]
            best_detection_score=data.get(
                "best_detection_score", data.get("det_score")
            ),
            phase=data.get("phase", "coarse"),
            cleavage=data.get("cleavage", False),
            cleavage_score=(
                None if data.get("cleavage_score") is None else float(data["cleavage_score"])
            ),
            cleavage_prominence=data.get("cleavage_prominence"),
        )


@dataclass(frozen=True, slots=True)
class Interval:
    """A continuous, padded appearance interval and its confidence summary."""

    start: float
    end: float
    max_similarity: float
    avg_similarity: float
    hits: int
    samples: int
    first_match: float
    last_match: float
    min_similarity: float | None = None
    phase_hits: tuple[tuple[str, int], ...] = ()
    cleavage_prominence: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        start = _finite_number(self.start, "start")
        end = _finite_number(self.end, "end")
        first_match = _finite_number(self.first_match, "first_match")
        last_match = _finite_number(self.last_match, "last_match")
        maximum = _finite_number(self.max_similarity, "max_similarity")
        average = _finite_number(self.avg_similarity, "avg_similarity")
        minimum = _optional_number(self.min_similarity, "min_similarity")
        if start < 0:
            raise ValueError("start must be non-negative")
        if end < start:
            raise ValueError("end must not precede start")
        if last_match < first_match:
            raise ValueError("last_match must not precede first_match")
        if not isinstance(self.hits, int) or isinstance(self.hits, bool) or self.hits < 1:
            raise ValueError("hits must be a positive integer")
        if (
            not isinstance(self.samples, int)
            or isinstance(self.samples, bool)
            or self.samples < self.hits
        ):
            raise ValueError("samples must be an integer greater than or equal to hits")
        if average > maximum or (minimum is not None and minimum > average):
            raise ValueError(
                "similarity statistics must satisfy min <= avg <= max"
            )

        phase_totals: dict[str, int] = {}
        for phase, count in self.phase_hits:
            if not isinstance(phase, str) or not phase:
                raise ValueError("phase hit names must be non-empty strings")
            if not isinstance(count, int) or isinstance(count, bool) or count < 1:
                raise ValueError("phase hit counts must be positive integers")
            phase_totals[phase] = phase_totals.get(phase, 0) + count
        normalised_phase_hits = sorted(phase_totals.items())
        if normalised_phase_hits and sum(count for _, count in normalised_phase_hits) != self.hits:
            raise ValueError("phase hit counts must sum to hits")

        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        object.__setattr__(self, "first_match", first_match)
        object.__setattr__(self, "last_match", last_match)
        object.__setattr__(self, "max_similarity", maximum)
        object.__setattr__(self, "avg_similarity", average)
        object.__setattr__(self, "min_similarity", minimum)
        object.__setattr__(self, "phase_hits", tuple(normalised_phase_hits))
        if getattr(self, "cleavage_prominence", None) is not None:
            object.__setattr__(self, "cleavage_prominence", _copy_json_object(self.cleavage_prominence))

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def match_ratio(self) -> float:
        return self.hits / self.samples

    @property
    def hit_count(self) -> int:
        """Alias that makes the meaning of :attr:`hits` explicit."""

        return self.hits

    def to_dict(self) -> JsonObject:
        """Convert to the stable JSON representation."""

        return {
            "start": self.start,
            "end": self.end,
            "duration": self.duration,
            "first_match": self.first_match,
            "last_match": self.last_match,
            "hits": self.hits,
            "samples": self.samples,
            "match_ratio": self.match_ratio,
            "min_similarity": self.min_similarity,
            "avg_similarity": self.avg_similarity,
            "max_similarity": self.max_similarity,
            "phase_hits": {phase: count for phase, count in self.phase_hits},
            "cleavage_prominence": self.cleavage_prominence,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Interval":
        phase_hits_value = data.get("phase_hits", {})
        if isinstance(phase_hits_value, Mapping):
            phase_hits = tuple(
                (str(phase), int(count)) for phase, count in phase_hits_value.items()
            )
        else:
            phase_hits = tuple((str(phase), int(count)) for phase, count in phase_hits_value)
        return cls(
            start=data["start"],
            end=data["end"],
            first_match=data.get("first_match", data["start"]),
            last_match=data.get("last_match", data["end"]),
            hits=int(data.get("hits", data.get("hit_count", 1))),
            samples=int(data.get("samples", data.get("hits", 1))),
            min_similarity=data.get("min_similarity"),
            avg_similarity=data["avg_similarity"],
            max_similarity=data["max_similarity"],
            phase_hits=phase_hits,
            cleavage_prominence=data.get("cleavage_prominence"),
        )


@dataclass(frozen=True, slots=True, order=True)
class TimeWindow:
    """Unscored time range used to schedule adaptive boundary refinement."""

    start: float
    end: float

    def __post_init__(self) -> None:
        start = _finite_number(self.start, "start")
        end = _finite_number(self.end, "end")
        if start < 0:
            raise ValueError("start must be non-negative")
        if end < start:
            raise ValueError("end must not precede start")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> JsonObject:
        return {"start": self.start, "end": self.end}


@dataclass(frozen=True, slots=True)
class ScanResult:
    """Complete persisted recognition result.

    ``settings`` may contain both scan and temporal settings.  Cache identity
    construction filters post-processing-only values separately.  The class
    does not recalculate intervals during deserialisation: persisted raw
    observations remain authoritative and can be reprocessed explicitly.
    """

    schema: ClassVar[str] = MATCHES_SCHEMA
    schema_version: ClassVar[int] = MATCHES_SCHEMA_VERSION

    video: str
    targets: tuple[str, ...] = ("target",)
    settings: Mapping[str, Any] = field(default_factory=dict)
    provider: str = ""
    model: str = ""
    reference_fingerprints: dict[str, tuple[Mapping[str, Any], ...]] = field(default_factory=dict)
    observations: tuple[Observation, ...] = ()
    intervals: tuple[Interval, ...] = ()
    stats: Mapping[str, Any] = field(default_factory=dict)
    scan_identity: str | None = None
    video_fingerprint: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.video, str) or not self.video:
            raise ValueError("video must be a non-empty string")
        if not isinstance(self.targets, tuple):
            raise ValueError("targets must be a tuple of strings")
        if not isinstance(self.provider, str) or not isinstance(self.model, str):
            raise TypeError("provider and model must be strings")
        if self.scan_identity is not None and not isinstance(self.scan_identity, str):
            raise TypeError("scan_identity must be a string or None")

        observations = tuple(
            item if isinstance(item, Observation) else Observation.from_dict(item)
            for item in self.observations
        )
        intervals = tuple(
            item if isinstance(item, Interval) else Interval.from_dict(item)
            for item in self.intervals
        )
        references = {
            str(k): tuple(_copy_json_object(item) for item in v)
            for k, v in self.reference_fingerprints.items()
        }
        video_fingerprint = (
            None
            if self.video_fingerprint is None
            else _copy_json_object(self.video_fingerprint)
        )

        object.__setattr__(self, "settings", _copy_json_object(self.settings))
        object.__setattr__(self, "stats", _copy_json_object(self.stats))
        object.__setattr__(self, "reference_fingerprints", references)
        object.__setattr__(self, "video_fingerprint", video_fingerprint)
        object.__setattr__(self, "observations", observations)
        object.__setattr__(self, "intervals", intervals)

    def to_dict(self) -> JsonObject:
        """Return the deterministic, versioned matches document."""

        return {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "video": self.video,
            "targets": list(self.targets),
            "settings": _copy_json_object(self.settings),
            "provider": self.provider,
            "model": self.model,
            "video_fingerprint": (
                None
                if self.video_fingerprint is None
                else _copy_json_object(self.video_fingerprint)
            ),
            "reference_fingerprints": {
                k: [_copy_json_object(item) for item in v]
                for k, v in self.reference_fingerprints.items()
            },
            "scan_identity": self.scan_identity,
            "observations": [item.to_dict() for item in self.observations],
            "intervals": [item.to_dict() for item in self.intervals],
            "stats": _copy_json_object(self.stats),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ScanResult":
        """Validate schema/version and parse a persisted result."""

        schema = data.get("schema")
        version = data.get("schema_version")
        if schema != MATCHES_SCHEMA:
            raise ValueError(f"unsupported matches schema: {schema!r}")
        if version not in (1, MATCHES_SCHEMA_VERSION):
            raise ValueError(
                f"unsupported matches schema version: {version!r}; "
                f"expected {MATCHES_SCHEMA_VERSION}"
            )
        
        if version == 1:
            target = data.get("target", "target")
            targets = (target,)
            ref_data = data.get("reference_fingerprints", ())
            if not isinstance(ref_data, Sequence) or isinstance(ref_data, (str, bytes)):
                raise TypeError("reference_fingerprints must be a sequence for v1")
            references = {target: tuple(ref_data)}
        else:
            targets = tuple(data.get("targets", ()))
            ref_data = data.get("reference_fingerprints", {})
            if not isinstance(ref_data, Mapping):
                raise TypeError("reference_fingerprints must be a mapping for v2")
            references = {str(k): tuple(v) for k, v in ref_data.items()}

        observations = data.get("observations", ())
        intervals = data.get("intervals", ())
        if not isinstance(observations, Sequence) or isinstance(observations, (str, bytes)):
            raise TypeError("observations must be a sequence")
        if not isinstance(intervals, Sequence) or isinstance(intervals, (str, bytes)):
            raise TypeError("intervals must be a sequence")
        return cls(
            video=data["video"],
            targets=targets,
            settings=data.get("settings", {}),
            provider=data.get("provider", ""),
            model=data.get("model", ""),
            video_fingerprint=data.get("video_fingerprint"),
            reference_fingerprints=references,
            scan_identity=data.get("scan_identity"),
            observations=tuple(Observation.from_dict(item) for item in observations),
            intervals=tuple(Interval.from_dict(item) for item in intervals),
            stats=data.get("stats", {}),
        )
