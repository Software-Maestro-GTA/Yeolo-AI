"""Propose daily candidates with bounded concurrent LLM requests.

Preserve completed days, retry temporary provider failures and close SDK clients."""

import asyncio
import json
import logging
import uuid
from datetime import date, timedelta
from typing import Any

import httpx
from langchain_core.exceptions import OutputParserException
from langchain_openai import ChatOpenAI
from openai import APIConnectionError, APIStatusError
from pydantic import ValidationError

from app.agent.course_area_plan import DayAreaPlan
from app.agent.course_state import (
    CourseDraft,
    DayTravelEstimate,
    DraftDay,
    PartialDraftError,
    TransportEstimate,
)
from app.agent.prompts import COURSE_CANDIDATE_PROMPT
from app.core.config import settings
from app.core.llm import get_abto
from app.schemas.course import (
    CourseRequestSchema,
)
from app.schemas.course_anchors import AnchorCandidates

logger = logging.getLogger(__name__)

DAILY_DRAFT_TIMEOUT_SECONDS = 60.0


MIN_DAILY_DRAFT_BUDGET_SECONDS = 10.0

_LOCAL_SCHEMA_KEYWORDS = frozenset({
    'default', 'description', 'title', 'pattern', 'format',
    'minLength', 'maxLength', 'minItems', 'maxItems', 'uniqueItems',
    'minimum', 'maximum', 'exclusiveMinimum', 'exclusiveMaximum', 'multipleOf',
})


def _candidate_response_schema() -> dict[str, Any]:
    """Keep the provider schema structural and leave bounds to CourseDraft validation."""
    schema = CourseDraft.model_json_schema()

    def simplify(node: dict[str, Any]) -> None:
        # Always ask for a label. Local parsing tolerates omissions to preserve
        # a searchable venue when the provider cannot supply its display name.
        if "display_name" in node.get("properties", {}) and "display_name" not in node.get("required", ()):
            node.setdefault("required", []).append("display_name")
        for keyword in _LOCAL_SCHEMA_KEYWORDS:
            node.pop(keyword, None)
        for members in ('properties', '$defs'):
            for nested in node.get(members, {}).values():
                simplify(nested)
        if 'items' in node:
            simplify(node['items'])
        for nested in node.get('anyOf', ()):  # Nullable estimates and legs.
            simplify(nested)

    simplify(schema)
    return {'name': CourseDraft.__name__, 'schema': schema, 'strict': False}


async def _draft_day_candidates(
    request: CourseRequestSchema,
    *,
    feedback: str = "",
    day_index: int,
    seed: str,
    deadline: float | None = None,
    area_plan: tuple[DayAreaPlan, ...] | None = None,
    generate_arrival_airports: bool = False,
    generate_departure_airports: bool = False,
    generate_lodgings: bool = False,
    estimate_arrival_transport: bool = False,
    estimate_departure_transport: bool = False,
    estimate_lodging: bool = False,
    retained_estimates: DayTravelEstimate | None = None,
) -> CourseDraft:
    """Generate exactly one assigned day, keeping whole-trip planning context.

    The SDK receives a valid 60-second deadline; the local timer additionally
    honors the shared absolute deadline. Calls with under ten seconds left skip
    the provider, allowing the caller to retain already completed days.

    Raises:
        TimeoutError: Insufficient budget to start, or local execution timed out.
        ValueError: The provider did not return exactly one day.
    """
    remaining = (
        DAILY_DRAFT_TIMEOUT_SECONDS
        if deadline is None
        else min(
            DAILY_DRAFT_TIMEOUT_SECONDS, deadline - asyncio.get_running_loop().time()
        )
    )
    if remaining < MIN_DAILY_DRAFT_BUDGET_SECONDS:
        raise TimeoutError("Insufficient budget to start a daily candidate request")
    assigned = date.fromisoformat(request.tripCondition.startDate) + timedelta(
        days=day_index
    )
    anchor_assignment = (
        "이번 일차의 days[0].anchor_candidates 지시: "
        f"arrival_airports는 {'항공 이동일 때 첫날 여행지 도착 공항 1~2개, 그 외에는 빈 배열' if generate_arrival_airports else '빈 배열'}, "
        f"departure_airports는 {'항공 이동일 때 마지막 날 여행지 출발 공항 1~2개, 그 외에는 빈 배열' if generate_departure_airports else '빈 배열'}, "
        f"lodgings는 {'이번 일차 저녁 이후에 숙박할 개별 숙소 1~2개' if generate_lodgings else '빈 배열'}입니다."
    )
    estimate_fields = [
        field
        for field, requested in (
            ("arrival_transport", estimate_arrival_transport),
            ("departure_transport", estimate_departure_transport),
            ("lodging_cost", estimate_lodging),
        )
        if requested
    ]
    known_costs = retained_estimates.model_dump_json(exclude_none=True) if retained_estimates else "{}"
    adults = settings.MYREALTRIP_ADULTS
    adult_count = adults if type(adults) is int and adults > 0 else 1
    estimate_assignment = (
        f"days[0].travel_estimate에서 작성할 항목: {', '.join(estimate_fields) or '없음'}. "
        f"그 밖의 항목은 null로 두세요. 기존 이동 방식과 추정액은 유지하세요: {known_costs}. "
        f"왕복 이동을 가정할 출발지는 서울이며, 편도 이동비는 성인 {adult_count}명 합계, 숙박비는 객실 1개 1박 기준입니다."
    )
    plan_text = json.dumps([
        {'day': index + 1, 'base_city': area.base_city, 'neighborhood': area.neighborhood}
        for index, area in enumerate(area_plan or ())
    ], ensure_ascii=False, separators=(',', ':'))
    assigned_area = area_plan[day_index].label if area_plan is not None else request.tripCondition.destinationCity
    context = (
        f"이번 호출은 {day_index + 1}일차 {assigned.isoformat()}만 생성합니다. days는 정확히 1개만 반환하세요.\n"
        f"전체 날짜 공통 거점 계획: {plan_text}\n"
        f"이번 일차 거점 도시 / 방문 동네: {assigned_area}\n"
        f"{anchor_assignment}\n{estimate_assignment}\n{feedback}"
    )
    # The provider deadline stays valid even when the local request expires sooner.
    abto = get_abto()
    sync_options = abto.openai_options()
    async_options = None
    try:
        async_options = abto.async_openai_options()
        model = ChatOpenAI(
            model=settings.COURSE_GEMINI_MODEL_NAME,
            use_responses_api=False,
            temperature=None,
            reasoning_effort=settings.GEMINI_THINKING_LEVEL,
            max_retries=0,
            timeout=DAILY_DRAFT_TIMEOUT_SECONDS,
            max_tokens=5000,
            **sync_options,
            http_async_client=async_options['http_client'],
        )
        chain = COURSE_CANDIDATE_PROMPT | model.with_structured_output(
            _candidate_response_schema(), method='json_schema',
        )
        async with asyncio.timeout(remaining):
            with abto.with_context(feature_id='course.candidates.generate', device_id=str(request.userId)):
                raw = await chain.ainvoke(
                    {
                        "language": "ko",
                        "mbti": request.mbti or "미제공",
                        "taste_profile": request.tasteProfile.model_dump_json()
                        if request.tasteProfile
                        else "미제공",
                        "trip_condition": request.tripCondition.model_dump_json(),
                        "feedback": context,
                        "seed": seed,
                    }
                )
        result = CourseDraft.model_validate(raw)
        if len(result.days) != 1:
            raise OutputParserException("Return only the assigned day in days")
        return result
    finally:
        try:
            try:
                if async_options is not None:
                    await async_options['http_client'].aclose()
            except Exception:  # noqa: BLE001 - client cleanup must not discard valid candidates
                logger.warning("Course model async client cleanup unavailable")
        finally:
            try:
                sync_options['http_client'].close()
            except Exception:  # noqa: BLE001 - preserve the original result or failure
                logger.warning("Course model client cleanup unavailable")


def _needs_transport_estimate(estimate: TransportEstimate | None) -> bool:
    return estimate is None or (estimate.mode != "none" and estimate.cost_krw is None)


def _retain_transport(
    retained: TransportEstimate | None, proposed: TransportEstimate | None,
) -> TransportEstimate | None:
    """Keep a known mode and amount, filling only compatible missing prices."""
    if retained is None:
        return proposed
    if _needs_transport_estimate(retained) and proposed is not None and proposed.mode == retained.mode:
        return proposed
    return retained


async def draft_candidates(
    request: CourseRequestSchema,
    *,
    feedback: str = "",
    pending_days: list[int] | None = None,
    existing_days: dict[int, DraftDay] | None = None,
    deadline: float | None = None,
    existing_anchors: dict[int, AnchorCandidates] | None = None,
    existing_travel_estimates: dict[int, DayTravelEstimate] | None = None,
    airports_required: bool | None = None,
    day_feedback: dict[int, str] | None = None,
    meal_refill_days: set[int] | None = None,
    planning_seed: str | None = None,
    area_plan: tuple[DayAreaPlan, ...] | None = None,
) -> CourseDraft:
    """Generate days concurrently; retry only failed calls and retain every success.

    Day indices are assigned by the caller, never inferred from model output.
    Cancellation always joins started children before returning.

    Args:
        request: Travel conditions and user preferences.
        feedback: Budget guidance and selected places for this trip.
        pending_days: Zero-based dates still requiring candidate proposals.
        existing_days: Successful proposals retained from previous calls.
        deadline: Shared absolute event-loop deadline, when supplied.
        existing_anchors: Zero-based dates with proposals from previous rounds.
        existing_travel_estimates: Date-specific estimates kept during repairs.
        airports_required: Optional airport eligibility override; by default
            each airport role follows its estimated transport mode.
        day_feedback: Slot-specific supplementation instructions per missing date.
        meal_refill_days: Dates limited to a single call for missing meals, including transport errors.
        planning_seed: Request-local seed for candidate variety.
        area_plan: Shared ordered base-city and neighborhood plan for every date.

    Returns:
        Complete candidate draft ordered by the requested dates.

    Raises:
        PartialDraftError: Some days remain unfinished; carries successful days.
        APIStatusError: A nonrecoverable Gateway/provider failure propagates.
    """
    days = dict(existing_days or {})
    pending = (
        list(range(request.tripCondition.totalDays))
        if pending_days is None
        else pending_days
    )
    retained_anchors = {index: day.anchor_candidates for index, day in days.items()}
    retained_anchors.update(existing_anchors or {})
    retained_travel = {index: day.travel_estimate for index, day in days.items()}
    retained_travel.update(existing_travel_estimates or {})
    last_index = request.tripCondition.totalDays - 1
    seed = planning_seed or uuid.uuid4().hex[:12]
    if area_plan is None:
        city_only = DayAreaPlan(base_city=request.tripCondition.destinationCity)
        area_plan = (city_only,) * request.tripCondition.totalDays
    elif len(area_plan) != request.tripCondition.totalDays:
        raise ValueError("Area plan must cover every trip date")
    if days:
        feedback += "\n유지할 다른 날짜의 장소(중복 금지): " + "; ".join(
            f"{index + 1}일차: "
            + ", ".join(candidate.name for candidate in day.candidates)
            for index, day in sorted(days.items())
        )
    lodging_hints = [
        f"{index + 1}일차: {', '.join(candidate.name for candidate in retained.lodgings)}"
        for index, retained in sorted(retained_anchors.items())
        if retained.lodgings
    ]
    if lodging_hints:
        feedback += (
            "\n이미 제안한 일차별 숙소: " + "; ".join(lodging_hints)
            + "\n인접 날짜의 방문 권역이 같거나 가까우면 숙소를 옮기지 말고 기존 후보를 우선하세요."
        )
    semaphore = asyncio.Semaphore(5)
    errors: dict[int, Exception] = {}

    async def one(index: int) -> None:
        retained = retained_anchors.get(index, AnchorCandidates())
        transport = retained_travel.get(index, DayTravelEstimate())
        arrival_day, departure_day = index == 0, index == last_index
        arrival_allowed = airports_required is not False and arrival_day and (
            transport.arrival_transport is None or transport.arrival_transport.mode == "air"
        )
        departure_allowed = airports_required is not False and departure_day and (
            transport.departure_transport is None or transport.departure_transport.mode == "air"
        )
        lodging_required = index < last_index
        async with semaphore:
            for attempt in range(2):
                started = asyncio.get_running_loop().time()
                try:
                    result = await _draft_day_candidates(
                        request,
                        feedback="\n".join(filter(None, (feedback, (day_feedback or {}).get(index)))),
                        day_index=index,
                        seed=seed,
                        deadline=deadline,
                        area_plan=area_plan,
                        generate_arrival_airports=arrival_allowed and not retained.arrival_airports,
                        generate_departure_airports=departure_allowed and not retained.departure_airports,
                        generate_lodgings=lodging_required and not retained.lodgings,
                        estimate_arrival_transport=arrival_day and _needs_transport_estimate(transport.arrival_transport),
                        estimate_departure_transport=departure_day and _needs_transport_estimate(transport.departure_transport),
                        estimate_lodging=lodging_required and transport.lodging_cost is None,
                        retained_estimates=transport,
                    )
                    day = result.days[0]
                    proposed = day.anchor_candidates
                    costs = day.travel_estimate
                    arrival = _retain_transport(transport.arrival_transport, costs.arrival_transport) if arrival_day else None
                    departure = _retain_transport(transport.departure_transport, costs.departure_transport) if departure_day else None
                    travel_estimate = DayTravelEstimate(
                        arrival_transport=arrival,
                        departure_transport=departure,
                        lodging_cost=(transport.lodging_cost or costs.lodging_cost) if lodging_required else None,
                    )
                    anchors = AnchorCandidates(
                        arrival_airports=(retained.arrival_airports or proposed.arrival_airports)
                        if arrival_allowed and (arrival is None or arrival.mode == "air") else [],
                        departure_airports=(retained.departure_airports or proposed.departure_airports)
                        if departure_allowed and (departure is None or departure.mode == "air") else [],
                        lodgings=(retained.lodgings or proposed.lodgings) if lodging_required else [],
                    )
                    days[index] = day.model_copy(update={
                        "anchor_candidates": anchors, "travel_estimate": travel_estimate,
                    })
                    errors.pop(index, None)
                    return
                except Exception as error:
                    provider_error = _draft_api_error(error)
                    logger.warning(
                        "Course daily draft failed",
                        extra={
                            "event": "course_draft_failed", "day": index + 1, "attempt": attempt + 1,
                            "error_type": type(error).__name__,
                            "provider_status": provider_error.status_code if provider_error is not None else None,
                            "duration_ms": round((asyncio.get_running_loop().time() - started) * 1000, 2),
                        },
                    )
                    if not _recoverable_draft(error):
                        raise
                    errors[index] = error
                    # Invalid model output needs slot feedback from the next graph round.
                    if isinstance(error, (ValidationError, OutputParserException)):
                        return
                    if attempt or (meal_refill_days and index in meal_refill_days) or (
                        deadline is not None
                        and deadline - asyncio.get_running_loop().time()
                        < MIN_DAILY_DRAFT_BUDGET_SECONDS + 0.2
                    ):
                        return
                    await asyncio.sleep(0.2)

    tasks = [asyncio.create_task(one(index)) for index in pending]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    if errors or len(days) != request.tripCondition.totalDays:
        raise PartialDraftError(days, errors)
    return CourseDraft(
        title=f"{request.tripCondition.destinationCity} {request.tripCondition.totalDays}일 여행",
        tags=[],
        days=[days[index] for index in range(request.tripCondition.totalDays)],
    )


def _draft_api_error(error: BaseException) -> APIStatusError | None:
    """Find a typed provider failure through wrappers without revisiting cycles."""
    pending = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, APIStatusError):
            return current
        if current.__context__ is not None:
            pending.append(current.__context__)
        if current.__cause__ is not None:
            pending.append(current.__cause__)
    return None


def _recoverable_draft(error: BaseException) -> bool:
    """Retry typed temporary provider/model failures while propagating cancellation."""
    if isinstance(error, asyncio.CancelledError):
        return False
    provider_error = _draft_api_error(error)
    if provider_error is not None:
        return provider_error.status_code == 429 or 500 <= provider_error.status_code < 600
    return isinstance(
        error,
        (
            TimeoutError,
            APIConnectionError,
            httpx.TimeoutException,
            httpx.NetworkError,
            OutputParserException,
            ValidationError,
        ),
    )
