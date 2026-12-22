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


def _meal_rank(visits: Sequence[Visit]) -> tuple[int, bool, tuple[int, ...]]:
    """Prefer verified name agreement, then restaurants for the evening meal.

    Args:
        visits: A full day or a combination of missing meals.
    Returns:
        Count of one-sided matches, dinner café flag and match ranks from
        weakest to strongest. A café at lunch carries no category penalty.
    """
    meals = [(candidate, venue) for candidate, venue in visits if candidate.meal in {"lunch", "dinner"}]
    return (
        sum(venue.match_kind in {"local_only", "display_only"} for _, venue in meals),
        any(candidate.meal == "dinner" and venue.place.category == "CAFE" for candidate, venue in meals),
        tuple(sorted((venue.match_rank for _, venue in meals), reverse=True)),
    )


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


def _limit_day_plans(ranked: list[list[Visit]], limit: int) -> list[list[Visit]]:
    """Keep alternative meals available if another day needs the top choice.

    Args:
        ranked: Compatible day plans in preference order.
        limit: Maximum plans per day in the cross-date search.
    Returns:
        Best plans for distinct pairs of meal IDs, plus options that can
        release shared sights, all in original preference order.
    """
    if len(ranked) <= limit:
        return ranked
    best_by_pair = {}
    for index, plan in enumerate(ranked):
        pair = tuple(
            _canonical_id(venue.place.placeId) for candidate, venue in plan
            if candidate.meal in {"lunch", "dinner"}
        )
        best_by_pair.setdefault(pair, index)
        if len(best_by_pair) == limit:
            break
    chosen = set(best_by_pair.values())
    # Nine meal pairs can otherwise tie on the same first three sights.
    # Keep a way to release each of those IDs to another date if possible.
    for visit in ranked[0]:
        if len(chosen) == limit:
            break
        if not _core_visit(visit):
            continue
        identifier = visit[1].place.placeId
        if all(identifier in _attraction_ids(ranked[i]) for i in chosen):
            for i, alternative in enumerate(ranked):
                if identifier not in _attraction_ids(alternative):
                    chosen.add(i)
                    break
    for index in range(limit):
        if len(chosen) == limit:
            break
        chosen.add(index)
    return [ranked[index] for index in sorted(chosen)]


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
        Most covered dates within the bound, then fewest one-sided matches
        and dinner cafés. Supplied plan order breaks remaining ties.
    """
    reserved = {_canonical_id(value) for value in reserved_ids}
    options = {
        index: [
            (plan, {_canonical_id(venue.place.placeId) for _, venue in plan}, _meal_rank(plan))
            for plan in plans
        ]
        for index, plans in day_plans.items()
    }
    order = sorted(options, key=lambda index: (len(options[index]), index))
    # The first plan for each date provides the best possible score without ID conflicts.
    first = [plans[0][2] for plans in options.values() if plans]
    target = (-len(first), sum(rank[0] for rank in first), sum(rank[1] for rank in first))
    best: dict[int, list[Visit]] = {}
    best_score = (0, 0, 0)
    visited = 0

    def search(
        offset: int, used: set[str], chosen: dict[int, list[Visit]], fallbacks: int, cafes: int,
    ) -> bool:
        nonlocal best, best_score, visited
        if visited >= search_budget:
            return True
        visited += 1
        score = (-len(chosen), fallbacks, cafes)
        if score < best_score:
            best = dict(chosen)
            best_score = score
            if score == target:
                return True
        possible_days = len(chosen) + len(order) - offset
        if (-possible_days, fallbacks, cafes) >= best_score:
            return False
        index = order[offset]
        for plan, ids, (one_sided, dinner_cafe, _) in options[index]:
            if len(ids) != len(plan) or used & ids:
                continue
            chosen[index] = plan
            if search(offset + 1, used | ids, chosen, fallbacks + one_sided, cafes + dinner_cafe):
                return True
            chosen.pop(index)
        return search(offset + 1, used, chosen, fallbacks, cafes)

    search(0, reserved, {}, 0, 0)
    return dict(sorted(best.items()))
