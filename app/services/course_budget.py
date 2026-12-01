"""Allocate venue budgets after travel estimates, then rank local choices."""

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from app.agent.tools.verified_maps import tourism_category_supported
from app.schemas.course import CourseRequestSchema, DayItinerarySchema

if TYPE_CHECKING:
    from app.agent.course_state import Visit


_TIERS = ('economy', 'standard', 'comfortable', 'premium')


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
        + '장소 cost에는 해당 방문의 식사·관람·체험 지출만 포함하세요. '
        '이 목적지의 식당·체험끼리 비교해 가성비와 상위 수준의 대안을 함께 제안하세요. '
        'budget_tier는 해당 도시 안에서 제안한 메뉴·체험의 상대적 수준이며 '
        '전 세계 공통 원화 기준이나 사용자의 요청 예산으로 등급을 정하지 마세요. '
        '현지 가격으로 필수 식사와 관광을 구성한 뒤, 예산 안에서 가능한 더 나은 식사·체험을 선택하세요. '
        '예산이 부족하면 실속 있는 현지 식사와 무료·저비용 명소를 유지하고, '
        '예산 여유가 있으면 실제로 더 높은 수준의 다른 식당과 특색 있는 체험을 제안하세요. '
        '표시된 budget_tier는 선택 성향이지 실제 품질 등급이나 현지 물가를 검증한 정보가 아닙니다. '
        '같은 장소의 가격을 예산에 맞춰 부풀리거나 예산을 전부 소진하려고 활동을 추가하지 마세요. '
        '음식·체험의 실제 예상 지출을 제안하고 적합한 상위 가격대 장소가 없으면 기존 실제 장소를 유지하세요. '
        '입장료가 있는 명소를 비용 미확인이라는 이유로 무료(0원)로 기재하지 마세요. '
        '예산 초과가 불가피하면 명소와 필수 식사를 유지하세요.'
    )


def budget_rank(
    selected: Sequence[Visit], daily_budget: float | None
) -> tuple[bool, float, float, int]:
    """Prefer affordable local meal/experience levels without rewarding price alone.

    Args:
        selected: Proposed visits whose place identities were already verified.
            Only their stated activity/meal estimates are available at this stage.
        daily_budget: Finite nonnegative KRW target, or None to disable ranking.
    Returns:
        Over-budget flag, excess amount, negative mean meal tier, and negative
        best paid tourism tier. The same allowance can buy different levels in
        different cities because candidate prices differ. Price does not break
        within-budget ties. One paid highlight satisfies the experience
        preference, leaving free highlights eligible. Tiers remain model
        proposals, not verified prices or provider quality ratings.
        Over-budget plans remain eligible for course assembly.
    Raises:
        ValueError: A caller bypasses validation with an invalid budget target.
    """
    if daily_budget is None:
        return False, 0.0, 0.0, 0
    if not math.isfinite(daily_budget) or daily_budget < 0:
        raise ValueError('Invalid daily budget target')
    excess = max(0.0, sum(candidate.cost for candidate, _ in selected) - daily_budget)
    meals = [
        _TIERS.index(candidate.budget_tier)
        for candidate, _ in selected
        if candidate.meal in {'lunch', 'dinner'}
    ]
    experiences = [
        _TIERS.index(candidate.budget_tier)
        for candidate, venue in selected
        if candidate.meal == 'none' and candidate.cost > 0
        and tourism_category_supported(venue.place.category)
    ]
    return (
        excess > 0,
        excess,
        -sum(meals) / len(meals) if meals else 0.0,
        -max(experiences, default=0),
    )
