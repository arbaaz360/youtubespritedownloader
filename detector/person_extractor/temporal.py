"""Convert independent frame observations into useful video intervals."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import math
from typing import Iterable, Sequence

from .types import Interval, Observation, ScanResult, TimeWindow

class _MatchContext(dict):
    def __missing__(self, key):
        return False

DEFAULT_CLEAVAGE_THRESHOLD = 0.55


def cleavage_positive(
    observation: Observation, threshold: float = DEFAULT_CLEAVAGE_THRESHOLD
) -> bool:
    """Apply the accept threshold to a stored continuous score.

    Scans written before continuous scoring existed only carry a boolean; those
    are honoured as-is so old matches files keep working, but they cannot be
    re-thresholded and must be rescanned to gain that ability.
    """

    score = getattr(observation, "cleavage_score", None)
    if score is None:
        return bool(getattr(observation, "cleavage", False))
    return float(score) >= threshold


def _evaluate_logic(
    observation: Observation,
    logic: str | None,
    require_cleavage: bool = False,
    cleavage_threshold: float = DEFAULT_CLEAVAGE_THRESHOLD,
) -> bool:
    if require_cleavage and not cleavage_positive(observation, cleavage_threshold):
        return False

    if not observation.matches:
        return require_cleavage

    if not logic:
        return any(observation.matches.values()) if observation.matches else False
    
    expr = logic.replace(" AND ", " and ").replace(" OR ", " or ").replace(" NOT ", " not ")
    
    try:
        ctx = _MatchContext(observation.matches)
        return bool(eval(expr, {"__builtins__": {}}, ctx))
    except Exception as e:
        raise ValueError(f"Invalid logic expression {logic!r}: {e}")



_TIME_EPSILON = 1e-9


def _non_negative(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a number, not bool")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a number") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return number


def _ordered(observations: Iterable[Observation]) -> tuple[Observation, ...]:
    """Validate and stably sort observations without changing the caller's data."""

    values = tuple(observations)
    for value in values:
        if not isinstance(value, Observation):
            raise TypeError("observations must contain Observation instances")
    return tuple(sorted(values, key=lambda item: item.timestamp))


def _group_positive_observations(
    observations: Sequence[Observation],
    miss_timeout: float,
    logic: str | None = None,
    require_cleavage: bool = False,
    cleavage_threshold: float = DEFAULT_CLEAVAGE_THRESHOLD,
) -> list[list[Observation]]:
    """Group hits while tolerating negative samples for ``miss_timeout`` seconds."""

    groups: list[list[Observation]] = []
    for observation in observations:
        if not _evaluate_logic(observation, logic, require_cleavage, cleavage_threshold):
            continue
        if (
            not groups
            or observation.timestamp - groups[-1][-1].timestamp
            > miss_timeout + _TIME_EPSILON
        ):
            groups.append([observation])
        else:
            groups[-1].append(observation)
    return groups


def _clamp_time(timestamp: float, duration: float | None) -> float:
    timestamp = max(0.0, timestamp)
    return timestamp if duration is None else min(duration, timestamp)


def _interval_from_groups(
    groups: Sequence[Sequence[Observation]],
    all_observations: Sequence[Observation],
    *,
    start: float,
    end: float,
    duration: float | None,
) -> Interval:
    hits = [observation for group in groups for observation in group]
    similarities = [
        max(observation.similarities.values()) if observation.similarities else 0.0
        for observation in hits
    ]

    evidence_start = min(observation.timestamp for observation in hits)
    evidence_end = max(observation.timestamp for observation in hits)
    sample_count = sum(
        evidence_start - _TIME_EPSILON
        <= observation.timestamp
        <= evidence_end + _TIME_EPSILON
        for observation in all_observations
    )
    phase_counts = Counter(observation.phase for observation in hits)
    average = math.fsum(similarities) / len(similarities)
    
    prominence = None
    max_cleavage_score = -1.0
    for obs in hits:
        score = obs.cleavage_score or 0.0
        if score > max_cleavage_score and obs.cleavage_prominence:
            max_cleavage_score = score
            prominence = obs.cleavage_prominence

    return Interval(
        start=_clamp_time(start, duration),
        end=_clamp_time(end, duration),
        first_match=_clamp_time(evidence_start, duration),
        last_match=_clamp_time(evidence_end, duration),
        hits=len(hits),
        samples=max(sample_count, len(hits)),
        min_similarity=min(similarities),
        avg_similarity=average,
        max_similarity=max(similarities),
        phase_hits=tuple(sorted(phase_counts.items())),
        cleavage_prominence=prominence,
    )


def build_intervals(
    observations: Iterable[Observation],
    duration: float | None = None,
    *,
    logic: str | None = None,
    miss_timeout: float = 1.5,
    pre_padding: float = 1.0,
    post_padding: float = 1.0,
    merge_gap: float = 2.0,
    require_cleavage: bool = False,
    cleavage_threshold: float = DEFAULT_CLEAVAGE_THRESHOLD,
) -> tuple[Interval, ...]:
    """Derive padded appearance intervals from raw recognition observations.

    Negative samples do not immediately close a range.  Instead, consecutive
    positive samples belong to the same evidence group when they are no more
    than ``miss_timeout`` seconds apart.  Padding is applied and clamped to the
    video bounds before groups separated by at most ``merge_gap`` are merged.

    The input objects are never mutated or discarded.  Similarity statistics
    are computed over positive observations, while ``samples`` also includes
    negative observations between the first and last evidence in a final
    interval.
    """

    miss_timeout = _non_negative(miss_timeout, "miss_timeout")
    pre_padding = _non_negative(pre_padding, "pre_padding")
    post_padding = _non_negative(post_padding, "post_padding")
    merge_gap = _non_negative(merge_gap, "merge_gap")
    if duration is not None:
        duration = _non_negative(duration, "duration")

    ordered = _ordered(observations)
    evidence_groups = _group_positive_observations(
        ordered, miss_timeout, logic, require_cleavage, cleavage_threshold
    )
    if not evidence_groups:
        return ()

    # Each entry retains its evidence groups so interval statistics can be
    # recomputed after padded ranges merge.
    ranges: list[tuple[float, float, list[list[Observation]]]] = []
    for group in evidence_groups:
        first = _clamp_time(group[0].timestamp, duration)
        last = _clamp_time(group[-1].timestamp, duration)
        start = _clamp_time(first - pre_padding, duration)
        end = _clamp_time(last + post_padding, duration)
        ranges.append((start, end, [group]))

    merged: list[tuple[float, float, list[list[Observation]]]] = []
    for start, end, groups in ranges:
        if not merged or start - merged[-1][1] > merge_gap + _TIME_EPSILON:
            merged.append((start, end, list(groups)))
            continue
        previous_start, previous_end, previous_groups = merged[-1]
        previous_groups.extend(groups)
        merged[-1] = (previous_start, max(previous_end, end), previous_groups)

    return tuple(
        _interval_from_groups(
            groups,
            ordered,
            start=start,
            end=end,
            duration=duration,
        )
        for start, end, groups in merged
    )


def candidate_refinement_windows(
    observations: Iterable[Observation],
    duration: float | None = None,
    *,
    logic: str | None = None,
    lookback: float = 2.0,
    lookahead: float = 2.0,
    miss_timeout: float = 1.5,
    merge_gap: float = 0.0,
    phase: str | None = "coarse",
    require_cleavage: bool = False,
    cleavage_threshold: float = DEFAULT_CLEAVAGE_THRESHOLD,
) -> tuple[TimeWindow, ...]:
    """Create merged high-resolution scan windows around coarse positive hits.

    By default only observations whose phase is ``"coarse"`` seed windows;
    this prevents a second adaptive pass from recursively expanding itself.
    Set ``phase=None`` to consider positive observations from every phase.
    Expanded windows that overlap (or are within ``merge_gap``) are merged and
    clamped to ``[0, duration]`` when duration is known.
    """

    lookback = _non_negative(lookback, "lookback")
    lookahead = _non_negative(lookahead, "lookahead")
    miss_timeout = _non_negative(miss_timeout, "miss_timeout")
    merge_gap = _non_negative(merge_gap, "merge_gap")
    if duration is not None:
        duration = _non_negative(duration, "duration")
    if phase is not None and (not isinstance(phase, str) or not phase):
        raise ValueError("phase must be a non-empty string or None")

    ordered = tuple(
        observation
        for observation in _ordered(observations)
        if phase is None or observation.phase == phase
    )
    groups = _group_positive_observations(
        ordered, miss_timeout, logic, require_cleavage, cleavage_threshold
    )
    windows = [
        TimeWindow(
            _clamp_time(group[0].timestamp - lookback, duration),
            _clamp_time(group[-1].timestamp + lookahead, duration),
        )
        for group in groups
    ]

    merged: list[TimeWindow] = []
    for window in windows:
        if (
            not merged
            or window.start - merged[-1].end > merge_gap + _TIME_EPSILON
        ):
            merged.append(window)
        else:
            merged[-1] = TimeWindow(merged[-1].start, max(merged[-1].end, window.end))
    return tuple(merged)


def rebuild_scan_result(
    result: ScanResult,
    duration: float | None = None,
    *,
    logic: str | None = None,
    miss_timeout: float = 1.5,
    pre_padding: float = 1.0,
    post_padding: float = 1.0,
    merge_gap: float = 2.0,
    require_cleavage: bool = False,
    cleavage_threshold: float = DEFAULT_CLEAVAGE_THRESHOLD,
) -> ScanResult:
    """Return ``result`` with intervals rebuilt, preserving all raw evidence."""

    intervals = build_intervals(
        result.observations,
        duration,
        logic=logic,
        miss_timeout=miss_timeout,
        pre_padding=pre_padding,
        post_padding=post_padding,
        merge_gap=merge_gap,
        require_cleavage=require_cleavage,
        cleavage_threshold=cleavage_threshold,
    )
    settings = dict(result.settings)
    settings.update(
        {
            "miss_timeout": float(miss_timeout),
            "pre_padding": float(pre_padding),
            "post_padding": float(post_padding),
            "merge_gap": float(merge_gap),
            "cleavage_threshold": float(cleavage_threshold),
        }
    )
    stats = dict(result.stats)
    stats.update(
        {
            "observation_count": len(result.observations),
            "match_observation_count": sum(
                _evaluate_logic(observation, logic, require_cleavage, cleavage_threshold)
                for observation in result.observations
            ),
            "interval_count": len(intervals),
            "compilation_duration": math.fsum(
                interval.duration for interval in intervals
            ),
        }
    )
    return replace(result, settings=settings, intervals=intervals, stats=stats)


# A concise alias reads naturally at call sites that load cached observations.
group_observations = build_intervals

