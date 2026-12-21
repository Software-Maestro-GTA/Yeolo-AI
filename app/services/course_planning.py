"""Select compatible visits and rank overlap with recently visited places."""

from collections.abc import Iterable, Sequence
from itertools import chain

from app.agent.course_area_plan import DayAreaPlan
from app.agent.course_state import Candidate, Visit
from app.agent.tools.verified_maps import (
    VerifiedPlace,
    meal_category_supported,
    tourism_category_supported,
)
from app.schemas.course import CourseRequestSchema
from app.services.course_diversity import (
    MAX_OVERLAP,
    normalize_area,
    overlap_scores,
)


def _required_role(candidate: Candidate, venue: VerifiedPlace | None = None) -> str | None:
    """Identify a mandatory slot consistently before and after a Maps lookup."""
    category = venue.place.category if venue else candidate.category
    if candidate.meal in ("lunch", "dinner") and meal_category_supported(category, candidate.meal):
        return candidate.meal
    if candidate.meal == "none" and tourism_category_supported(category):
        return "none"
    return None


def _core_visit(item: Visit) -> bool:
    """Count only sightseeing stops towards the required daily visits."""
    return _required_role(*item) == "none"


def _attraction_ids(visits: Iterable[Visit]) -> set[str]:
    return {visit[1].place.placeId for visit in visits if _core_visit(visit)}


def _pace_limit(request: CourseRequestSchema) -> int:
    pace = (
        request.tasteProfile.travelPaceDensity if request.tasteProfile else "balanced"
    )
    return {"slow_stay": 5, "long_stay": 5, "dense_schedule": 7}.get(pace, 6)


def _selection_metadata(
    selected: list[list[Visit]], area_plan: Sequence[DayAreaPlan] = ()
) -> dict[str, list[str]]:
    """Collect selected attraction IDs and the original daily area plan for history.

    Args:
        selected: Visits in itinerary date order.
        area_plan: Optional day plans in the same order.
    Returns:
        Unique attraction IDs and normalized labels, last day first. Days
        planned with a fallback city alone contribute no neighborhood.
    """
    areas = [
        normalize_area(area.label)
        for day, area in zip(selected, area_plan)
        if day and area.neighborhood
    ]
    return {
        "attraction_ids": sorted(_attraction_ids(chain.from_iterable(selected))),
        "areas": list(dict.fromkeys(reversed(areas))),
    }


def _diversity_rank(path: list[Visit], profiles: list[dict]) -> tuple[bool, float, float]:
    """Compare venue IDs because all alternatives share the same planned area."""
    scores = overlap_scores(
        [venue.place.placeId for _, venue in path],
        _attraction_ids(path),
        profiles,
    )
    return (
        max(scores.values()) > MAX_OVERLAP,
        scores["attraction_overlap"],
        scores["place_overlap"],
    )


def _canonical_id(value: str) -> str:
    return value.strip().removeprefix("places/")


def _choose_disjoint_plans(
    day_plans: dict[int, list[list[Visit]]],
    reserved_ids: set[str],
    search_budget: int = 5000,
) -> dict[int, list[Visit]]:
    """Cover as many disjoint dates as possible in the supplied plan order.

    Args:
        day_plans: Already ranked visit alternatives per day.
        reserved_ids: Verified venues already committed to other days.
        search_budget: Existing bound on explored assignments.
    Returns:
        First assignment found with the most covered dates within the bound.
    """
    reserved = {_canonical_id(value) for value in reserved_ids}
    options = {
        index: [
            (plan, {_canonical_id(venue.place.placeId) for _, venue in plan})
            for plan in plans
        ]
        for index, plans in day_plans.items()
    }
    order = sorted(options, key=lambda index: (len(options[index]), index))
    best: dict[int, list[Visit]] = {}
    visited = 0

    def search(offset: int, used: set[str], chosen: dict[int, list[Visit]]) -> bool:
        nonlocal best, visited
        if visited >= search_budget:
            return False
        visited += 1
        if len(chosen) > len(best):
            best = dict(chosen)
        if offset == len(order):
            return len(chosen) == len(order)
        possible_days = len(chosen) + len(order) - offset
        if possible_days <= len(best):
            return False
        index = order[offset]
        for plan, ids in options[index]:
            if len(ids) != len(plan) or used & ids:
                continue
            chosen[index] = plan
            if search(offset + 1, used | ids, chosen):
                return True
            chosen.pop(index)
        return search(offset + 1, used, chosen)

    search(0, reserved, {})
    return dict(sorted(best.items()))
