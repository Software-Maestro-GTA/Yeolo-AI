"""Select compatible visits and rank geographic and experiential diversity."""

from app.agent.course_state import Visit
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
    planning_overlap,
)
from app.services.course_reasons import CAFE


def _meal_capable(venue: VerifiedPlace) -> bool:
    return any(
        meal_category_supported(venue.place.category, meal)
        for meal in ("lunch", "dinner")
    )


def _core_visit(item: Visit) -> bool:
    """Count verified sightseeing venues; food and cafe stops never replace them."""
    candidate, venue = item
    return (
        candidate.meal == "none"
        and tourism_category_supported(venue.place.category)
        and not _meal_capable(venue)
        and venue.place.category not in CAFE
    )


def _pace_limit(request: CourseRequestSchema) -> int:
    pace = (
        request.tasteProfile.travelPaceDensity if request.tasteProfile else "balanced"
    )
    return {"slow_stay": 5, "long_stay": 5, "dense_schedule": 7}.get(pace, 6)


def _selection_metadata(selected: list[list[Visit]]) -> dict:
    """Remember only selected attraction IDs and their original model choices."""
    attractions = [
        (candidate, venue)
        for day in selected
        for candidate, venue in day
        if _core_visit((candidate, venue))
    ]
    return {
        "attraction_ids": sorted({venue.place.placeId for _, venue in attractions}),
        "areas": sorted(
            {
                normalize_area(candidate.planned_area)
                for candidate, _ in attractions
                if candidate.planned_area.strip()
            }
        ),
        "experiences": sorted(
            {value for candidate, _ in attractions for value in candidate.experiences}
        ),
    }


def _diversity_rank(path: list[Visit], profiles: list[dict]) -> tuple:
    metadata = _selection_metadata([path])
    scores = overlap_scores(
        [venue.place.placeId for _, venue in path], metadata["attraction_ids"], profiles
    )
    # Rank diversity after the common visit floor; extra stops are optional.
    areas = {
        normalize_area(candidate.planned_area)
        for candidate, _ in path
        if candidate.planned_area.strip()
    }
    area_overlap = planning_overlap(metadata["areas"], profiles, "areas")
    misses_target = (
        max(scores["attraction_overlap"], scores["place_overlap"], area_overlap)
        > MAX_OVERLAP
    )
    return (
        misses_target,
        scores["attraction_overlap"],
        scores["place_overlap"],
        area_overlap,
        max(0, len(areas) - 1),
        planning_overlap(metadata["experiences"], profiles, "experiences"),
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
