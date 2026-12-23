"""Exercise meal quality and date conflicts after Places matching."""

from typing import Literal

import pytest

from app.agent.course_nodes import MAX_DAY_OPTIONS, _complete_options, _partial_day
from app.agent.course_state import Candidate, Visit
from app.agent.tools.verified_maps import InternalPlaceSchema, MatchKind, VerifiedPlace
from app.services.course_planning import _choose_disjoint_plans


def _visit(
    name: str,
    meal: Literal["none", "lunch", "dinner"] = "none",
    match: MatchKind = "exact",
    *,
    cafe: bool = False,
) -> Visit:
    category = "CAFE" if cafe else "SPOT" if meal == "none" else "FOOD"
    candidate = Candidate(
        name=name, meal=meal, category=category, **({"meal_menu": "파스타"} if cafe else {}),
    )
    place = InternalPlaceSchema(placeId=name, placeName=name, category=category)
    return candidate, VerifiedPlace(place, match_kind=match)


@pytest.mark.parametrize("complete", [True, False])
@pytest.mark.parametrize(("match", "expected"), [
    ("exact", "restaurant"),
    ("overlap", "restaurant"),
    ("local_only", "cafe"),
])
def test_lunch_cafe_and_dinner_restaurant_preference(
    complete: bool, match: MatchKind, expected: str,
) -> None:
    """Name agreement outranks fallback, and dinner then favors a restaurant."""
    visits = [
        _visit("lunch-cafe", "lunch", cafe=True), _visit("other-lunch", "lunch"),
        _visit("cafe", "dinner", cafe=True), _visit("restaurant", "dinner", match),
    ]
    if complete:
        visits.extend(_visit(str(index)) for index in range(3))
        chosen = _complete_options([], visits, [], 100000)[0]
    else:
        chosen = _partial_day([], visits, set())
    assert [candidate.name for candidate, _ in chosen if candidate.meal != "none"] == ["lunch-cafe", expected]


def test_fallback_only_fills_slots_without_a_stronger_distinct_match() -> None:
    visits = [
        _visit("display", "lunch", "display_only"), _visit("local", "lunch", "local_only"),
        _visit("shared", "lunch"), _visit("shared", "dinner"),
    ]
    chosen = _partial_day([], visits, set())
    assert [candidate.name for candidate, _ in chosen] == ["local", "shared"]


def test_other_sights_cannot_crowd_out_the_only_disjoint_lunch() -> None:
    sights = [_visit(str(index)) for index in range(6)]
    dinner = _visit("dinner", "dinner")
    exact = _visit("shared", "lunch")
    overlap = _visit("alternate", "lunch", "overlap")
    fallback = _visit("fallback", "lunch", "local_only")
    plans = _complete_options([], [*sights, dinner, fallback, overlap, exact], [], 100000)
    assert len(plans) == MAX_DAY_OPTIONS
    assert exact in plans[0]
    assigned = _choose_disjoint_plans({0: plans}, {"places/shared"})
    assert overlap in assigned[0] and fallback not in assigned[0]


@pytest.mark.parametrize("cafe", [False, True])
def test_shared_restaurant_goes_to_day_without_a_strong_alternative(cafe: bool) -> None:
    shared = _visit("shared", "dinner")
    strong = _visit("alternative", "dinner", "overlap")
    spare = _visit("spare", "dinner", "exact" if cafe else "local_only", cafe=cafe)
    plans = {0: [[shared], [strong]], 1: [[shared], [spare]]}
    assert _choose_disjoint_plans(plans, set()) == {0: [strong], 1: [shared]}


def test_three_candidates_per_meal_still_allow_shared_sights_on_another_date() -> None:
    sights = [_visit(f"sight-{n}") for n in range(5)]
    meals = [_visit(f"{role}-{n}", role) for role in ("lunch", "dinner") for n in range(3)]
    plans = _complete_options([], [*sights, *meals], [], 100000)
    for sight in sights[:3]:
        occupied = {sight[1].place.placeId}
        chosen = _choose_disjoint_plans({0: plans}, occupied)
        assert len(chosen[0]) == 5 and sight not in chosen[0]
