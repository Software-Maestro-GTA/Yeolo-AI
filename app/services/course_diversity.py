"""Compare remembered provider IDs and independently generated planning choices."""

import unicodedata
from collections.abc import Iterable

MAX_OVERLAP = .4


def normalize_area(value: str) -> str:
    """Normalize planning text without claiming geographic alias equivalence."""
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def normalize_place_name(value: str) -> str:
    """Return a place-name lookup key without case, spacing, or punctuation."""
    return ''.join(char for char in normalize_area(value) if char.isalnum())


def _overlap(current: set[str], previous: set[str]) -> float:
    return len(current & previous) / min(len(current), len(previous)) if current and previous else 0.


def overlap_scores(place_ids: Iterable[str], attraction_ids: Iterable[str], recent_profiles: list[dict]) -> dict[str, float]:
    """Return maximum individual-history overlap, including subset repetition.

    Args:
        place_ids: Selected provider IDs for the proposed course.
        attraction_ids: Selected non-meal attraction IDs.
        recent_profiles: Previous courses; old ID-only entries remain supported.
    Returns:
        Maximum place and comparable attraction overlaps, between zero and one.
    """
    places, attractions = set(place_ids), set(attraction_ids)
    return {
        'place_overlap': max((_overlap(places, set(item.get('place_ids', []))) for item in recent_profiles), default=0.),
        'attraction_overlap': max((_overlap(attractions, set(item.get('attraction_ids', []))) for item in recent_profiles), default=0.),
    }


def clean_metadata(metadata: dict | None, place_ids: set[str]) -> dict:
    """Whitelist IDs and bounded model planning text; discard provider content."""
    source = metadata or {}
    areas = dict.fromkeys(
        normalize_area(value)[:100]
        for value in source.get('areas', [])
        if isinstance(value, str) and value.strip()
    )
    return {
        'attraction_ids': sorted(set(source.get('attraction_ids', [])) & place_ids),
        'areas': list(areas)[:30],
    }
