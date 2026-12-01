"""Verify proposed airport endpoints and nightly lodging with Text Search."""

import asyncio
import logging
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from app.agent.tools.verified_maps import (
    Destination,
    VerifiedMapsProvider,
    VerifiedPlace,
)
from app.schemas.course import CourseRequestSchema
from app.schemas.course_anchors import (
    AirportCandidate,
    AnchorCandidates,
    NamedLodgingCandidate,
)
from app.services.display_language import is_korean_text
from app.services.place_categories import map_actual_place_category

logger = logging.getLogger(__name__)
ANCHOR_LOOKUP_TIMEOUT_SECONDS = 12.0

type AnchorCandidate = AirportCandidate | NamedLodgingCandidate


@dataclass(frozen=True)
class ResolvedCourseAnchors:
    """Verified locations to place at the flight endpoints and on overnight dates."""

    arrival_airport: VerifiedPlace | None = None
    departure_airport: VerifiedPlace | None = None
    lodgings: dict[int, VerifiedPlace] = field(default_factory=dict)


def _clean_name(value: str) -> str:
    return ' '.join(unicodedata.normalize('NFKC', value).split())


async def resolve_course_anchors(
    request: CourseRequestSchema,
    destination: Destination,
    candidates: dict[int, AnchorCandidates],
    provider: VerifiedMapsProvider,
    *,
    arrival_airport_required: bool,
    departure_airport_required: bool,
    day_destinations: tuple[Destination, ...] | None = None,
    deadline: float | None = None,
) -> ResolvedCourseAnchors:
    """Resolve the first valid alternative for each optional itinerary location.

    Args:
        request: Trip duration used to select eligible anchor dates.
        destination: Country and city used to scope Text Search.
        candidates: Proposed locations by zero-based day index, in priority order.
        provider: Request-scoped Maps client that bounds concurrent requests.
        arrival_airport_required: Whether the inbound leg uses an airport.
        departure_airport_required: Whether the outbound leg uses an airport.
        day_destinations: Optional city-specific scope for each date of a regional trip.
        deadline: Optional absolute deadline in the current event loop's clock.
    Returns:
        Verified airport endpoints and lodging by overnight day index. Each
        unresolved slot is omitted while verified peers remain available.
    Raises:
        asyncio.CancelledError: Caller cancellation after all active tasks are joined.
    """
    loop = asyncio.get_running_loop()
    expires = min(loop.time() + ANCHOR_LOOKUP_TIMEOUT_SECONDS, deadline if deadline is not None else float('inf'))
    if expires <= loop.time():
        return ResolvedCourseAnchors()

    lookups: dict[tuple[Destination, str, str, str], asyncio.Task[VerifiedPlace | None]] = {}

    async def search(candidate: AnchorCandidate, scope: Destination) -> VerifiedPlace | None:
        # The shared result contains the search label. Each slot applies its
        # own display name, which is not used to match a Google place.
        query = candidate.model_copy(update={'display_name': ''})
        is_airport = isinstance(query, AirportCandidate)
        category = 'AIRPORT' if is_airport else 'LODGING'
        try:
            async with asyncio.timeout_at(expires):
                if is_airport:
                    venue = await provider.search_airport_candidate(query, scope)
                else:
                    venue = await provider.search_lodging(query, scope)
        except Exception:  # noqa: BLE001 - optional lookups cannot discard daily visits
            logger.info('Optional trip location unavailable: category=%s', category)
            return None
        if (isinstance(venue, VerifiedPlace)
                and re.fullmatch(r'[A-Za-z0-9_-]+', venue.place.placeId.removeprefix('places/'))
                and map_actual_place_category(venue.place.category) == category):
            return venue
        return None

    async def resolve(index: int, alternatives: Sequence[AnchorCandidate]) -> VerifiedPlace | None:
        scope = day_destinations[index] if day_destinations else destination
        for candidate in alternatives:
            if loop.time() >= expires:
                return None
            key = (
                scope,
                candidate.iata_code if isinstance(candidate, AirportCandidate) else '',
                _clean_name(candidate.name).casefold(),
                _clean_name(candidate.english_name).casefold(),
            )
            task = lookups.get(key)
            if task is None:
                task = asyncio.create_task(search(candidate, scope))
                lookups[key] = task
            venue = await task
            if venue is not None:
                label = _clean_name(candidate.display_name)
                if len(label) <= 160 and is_korean_text(label) and label != venue.place.placeName:
                    return replace(venue, place=venue.place.model_copy(update={'placeName': label}))
                return venue
        return None

    last_day = request.tripCondition.totalDays - 1
    first = candidates.get(0)
    last = candidates.get(last_day)
    arrival = asyncio.create_task(resolve(0, first.arrival_airports if arrival_airport_required and first else ()))
    departure = asyncio.create_task(resolve(last_day, last.departure_airports if departure_airport_required and last else ()))
    lodgings = {
        index: asyncio.create_task(resolve(index, anchors.lodgings))
        for index, anchors in candidates.items()
        if 0 <= index < last_day and anchors.lodgings
    }
    slots = [arrival, departure, *lodgings.values()]
    try:
        await asyncio.gather(*slots)
    finally:
        tasks = [*slots, *lookups.values()]
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return ResolvedCourseAnchors(
        arrival_airport=arrival.result(),
        departure_airport=departure.result(),
        lodgings={index: venue for index, task in lodgings.items() if (venue := task.result()) is not None},
    )
