"""Verify soft budget choices and arithmetic use only known numeric KRW costs."""

from typing import Literal

import pytest
from pydantic import ValidationError

from app.agent.course_nodes import _complete_options, _missing_roles
from app.agent.course_state import Candidate, Visit
from app.agent.tools.verified_maps import (
    InternalPlaceSchema,
    VerifiedPlace,
)
from app.schemas.course import CourseRequestSchema
from app.services.course_budget import (
    budget_guidance,
    budget_rank,
    daily_place_budget,
)


def request(budget=300000, days=3):
    return CourseRequestSchema.model_validate({
        'userId': '550e8400-e29b-41d4-a716-446655440000', 'language': 'ko', 'mbti': 'INTJ',
        'tripCondition': {
            'destinationCountry': '대한민국', 'destinationCity': '서울',
            'startDate': '2026-10-15', 'totalDays': days, 'budget': budget,
        },
    })


def visit(name: str, cost: int, meal: Literal['none', 'lunch', 'dinner'] = 'none') -> Visit:
    category = 'CULTURE' if meal == 'none' else 'FOOD'
    return (
        Candidate(name=name, meal=meal, cost=cost, category=category, stay_minutes=30),
        VerifiedPlace(InternalPlaceSchema(
            placeId=name, placeName=name, category=category,
        )),
    )


def alternatives():
    return [
        visit('paid-a', 20000), visit('lunch', 10000, 'lunch'),
        visit('paid-b', 20000), visit('dinner', 10000, 'dinner'),
        visit('paid-c', 20000), visit('free-a', 0), visit('free-b', 0), visit('free-c', 0),
    ]


@pytest.mark.parametrize(('budget', 'expected'), [
    (None, (False, 0.0)), (10000, (False, 0.0)),
    (5000, (False, 0.0)), (4000, (True, 1000.0)),
    (0, (True, 5000.0)),
])
def test_budget_rank_keeps_over_budget_options_eligible(
    budget: float | None, expected: tuple[bool, float],
) -> None:
    assert budget_rank([visit('museum', 5000)], budget) == expected


def test_affordable_paid_visits_do_not_outrank_free_highlights() -> None:
    assert budget_rank([visit('park', 0)], 100000) == budget_rank([visit('museum', 90000)], 100000)


@pytest.mark.parametrize('invalid', [float('nan'), float('inf'), float('-inf'), -1])
def test_nonfinite_or_negative_budget_targets_are_rejected(invalid):
    with pytest.raises(ValueError, match='Invalid daily budget'):
        budget_rank([visit('museum', 5000)], invalid)
    with pytest.raises(ValidationError):
        request(budget=invalid)


def test_budget_prefers_complete_affordable_plan_and_original_order_cannot_override_it() -> None:
    choices = alternatives()
    best = _complete_options([], choices, [], 20000)[0]
    assert budget_rank(best, 20000) == (False, 0.0)
    assert sum(candidate.cost for candidate, _ in best) == 20000
    assert _missing_roles(best) == {}


def test_low_budget_never_discards_a_valid_five_place_course() -> None:
    plans = _complete_options([], alternatives(), [], 1)
    assert plans and _missing_roles(plans[0]) == {}
    assert budget_rank(plans[0], 1) == (True, 19999.0)


def test_visit_floor_stays_ahead_of_cheaper_four_place_plan():
    choices = [visit('a', 0), visit('lunch', 1000, 'lunch'), visit('b', 0), visit('dinner', 1000, 'dinner'), visit('c', 50000)]
    plans = _complete_options([], choices, [], 2000)
    assert len(plans[0]) == 5 and _missing_roles(plans[0]) == {}
    assert sum(candidate.cost for candidate, _ in plans[0]) == 52000


@pytest.mark.parametrize(('travel_cost', 'expected'), [
    (150000, 50000),
    (175000, 125000 / 3),
    (460000, 0),
])
def test_daily_allowance_subtracts_estimates_once(travel_cost, expected):
    assert daily_place_budget(request(), travel_cost) == pytest.approx(expected)


def test_missing_or_not_applicable_travel_components_do_not_reserve_activity_budget():
    assert daily_place_budget(request(days=1)) == 300000


def test_guidance_uses_destination_and_allowance_without_global_price_bands() -> None:
    low, high = request(500000), request(10000000)
    for candidate_request in (low, high):
        guidance = budget_guidance(candidate_request)
        assert '대한민국 / 서울' in guidance
        assert f'전체 여행 예산(KRW): {candidate_request.tripCondition.budget:.0f}' in guidance
        assert '이미 확보한 왕복 이동·숙박 추정액' not in guidance
        assert '해당 도시' in guidance
        assert 'budget_tier' not in guidance
    follow_up = budget_guidance(low, 200000)
    assert '이미 확보한 왕복 이동·숙박 추정액(KRW): 200000' in follow_up
    assert '현재 일별 장소·식사 예산 목표(KRW): 100000' in follow_up
    assert '부풀리거나' in budget_guidance(high)


@pytest.mark.parametrize(('price_multiplier', 'expected_meal_cost'), [(1, 15000), (10, 20000)])
def test_local_prices_affect_affordability_without_modifying_candidate_costs(
    price_multiplier: int, expected_meal_cost: int,
) -> None:
    choices = [visit('free-a', 0), visit('free-b', 0), visit('free-c', 0)]
    for meal in ('lunch', 'dinner'):
        choices.extend([
            visit(f'special-{meal}', 15000 * price_multiplier, meal),
            visit(f'value-{meal}', 2000 * price_multiplier, meal),
        ])
    original_costs = {candidate.name: candidate.cost for candidate, _ in choices}
    best = _complete_options([], choices, [], 50000)[0]
    assert {candidate.cost for candidate, _ in best if candidate.meal != 'none'} == {expected_meal_cost}
    assert len(best) == 5 and _missing_roles(best) == {}
    assert all(candidate.cost == original_costs[candidate.name] for candidate, _ in best)


def test_joint_meal_cost_breaks_ties_only_when_over_budget() -> None:
    cheap = [visit('value-lunch', 10000, 'lunch'), visit('value-dinner', 10000, 'dinner')]
    special = [visit('special-lunch', 40000, 'lunch'), visit('special-dinner', 40000, 'dinner')]
    assert budget_rank(special, 50000) == (True, 30000.0)
    assert budget_rank(cheap, 50000) < budget_rank(special, 50000)
    assert budget_rank(cheap, 100000) == budget_rank(special, 100000)


def test_affordable_options_defer_to_diversity_before_proposal_order() -> None:
    recent = [{'attraction_ids': ['paid-a', 'paid-b', 'paid-c']}]
    best = _complete_options([], alternatives(), recent, 100000)[0]
    assert {candidate.name for candidate, _ in best} == {
        'free-a', 'free-b', 'free-c', 'lunch', 'dinner',
    }


def test_budget_preserves_affordable_proposal_order_and_free_highlights() -> None:
    choices = [
        visit('free-a', 0), visit('local-lunch', 10000, 'lunch'),
        visit('free-b', 0), visit('special-dinner', 150000, 'dinner'),
        visit('special-experience', 80000), visit('local-dinner', 15000, 'dinner'),
        visit('special-lunch', 100000, 'lunch'), visit('free-c', 0),
    ]
    low = _complete_options([], choices, [], 50000)[0]
    high = _complete_options([], choices, [], 500000)[0]
    assert {candidate.name for candidate, _ in low} == {
        'free-a', 'free-b', 'free-c', 'local-lunch', 'local-dinner',
    }
    assert {candidate.name for candidate, _ in high} == {
        'free-a', 'free-b', 'local-lunch', 'special-dinner', 'special-experience',
    }
    assert sum(candidate.cost for candidate, _ in high) == 240000
    assert _missing_roles(low) == _missing_roles(high) == {}
