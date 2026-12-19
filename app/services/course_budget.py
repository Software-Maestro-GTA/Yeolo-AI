"""Allocate venue budgets after travel estimates, then rank local choices."""

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from app.schemas.course import CourseRequestSchema, DayItinerarySchema

if TYPE_CHECKING:
    from app.agent.course_state import Visit


def course_cost(days: Sequence[DayItinerarySchema]) -> int:
    """Sum validated place estimates.

    Args:
        days: Checked course days with individual stop costs.
    Returns:
        Nonnegative KRW subtotal for the supplied stops.
    """
    return sum(stop.cost for day in days for stop in day.stops)


def daily_place_budget(
    request: CourseRequestSchema, travel_cost: int = 0
) -> float:
    """Allocate activities after resolved round-trip travel and all hotel nights.

    Args:
        request: Validated finite KRW amount and positive trip duration.
        travel_cost: Sum of available transport and lodging estimates in KRW.
    Returns:
        Nonnegative daily allowance after subtracting each component once.
        No percentage reserve is subtracted again. An exceeded budget leaves
        a zero soft target and never blocks generation.
    """
    remaining = request.tripCondition.budget - travel_cost
    return max(0.0, remaining) / request.tripCondition.totalDays


def budget_guidance(
    request: CourseRequestSchema, travel_cost: int = 0
) -> str:
    """Describe the activity allowance and destination-relative venue choices.

    Args:
        request: Validated whole-trip KRW budget and duration.
        travel_cost: Sum of travel estimates retained from previous drafts.
    Returns:
        Model instructions distinguishing included travel costs from venue costs.
    """
    trip = request.tripCondition
    allocation = (
        f'이미 확보한 왕복 이동·숙박 추정액(KRW): {travel_cost}. '
        f'현재 일별 장소·식사 예산 목표(KRW): {daily_place_budget(request, travel_cost):.0f}. '
        if travel_cost else
        f'전체 여행 예산(KRW): {trip.budget:.0f}. 왕복 이동·숙박에 필요한 지출을 고려한 뒤 장소·식사에 배분하세요. '
    )
    return (
        f'목적지: {trip.destinationCountry} / {trip.destinationCity}. '
        + allocation
        + '장소 cost에는 해당 도시의 현지 가격을 기준으로 식사·관람·체험 예상 지출만 원화로 적으세요. '
        '예산이 부족하면 실속 있는 현지 식사와 무료·저비용 명소를 유지하고, '
        '예산 여유가 있으면 그 안에서 더 좋은 식당과 특색 있는 체험을 우선 제안하세요. '
        '같은 장소의 가격을 예산에 맞춰 부풀리거나 예산을 전부 소진하려고 활동을 추가하지 마세요. '
        '입장료가 있는 명소를 비용 미확인이라는 이유로 무료(0원)로 기재하지 마세요. '
        '예산 초과가 불가피하면 명소와 필수 식사를 유지하세요.'
    )


def budget_rank(
    selected: Sequence[Visit], daily_budget: float | None
) -> tuple[bool, float]:
    """Rank proposed visits by the amount over the daily allowance.

    Args:
        selected: Proposed visits whose place identities were already verified.
            Only their stated activity/meal estimates are available at this stage.
        daily_budget: Finite nonnegative KRW target, or None to disable ranking.
    Returns:
        Over-budget flag and excess in KRW. Affordable options tie so that
        diversity and proposal order can decide. Plans over budget remain
        eligible, with smaller shortfalls preferred.
    Raises:
        ValueError: A caller bypasses validation with an invalid budget target.
    """
    if daily_budget is None:
        return False, 0.0
    if not math.isfinite(daily_budget) or daily_budget < 0:
        raise ValueError('Invalid daily budget target')
    excess = max(0.0, sum(candidate.cost for candidate, _ in selected) - daily_budget)
    return excess > 0, excess
