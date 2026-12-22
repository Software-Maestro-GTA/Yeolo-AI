"""Resolve proposed venues to Google IDs and assemble complete course days.

Matched visits and completed dates are request-local and survive supplementation.
Only Text Search is used to obtain provider place identities.
"""

import asyncio
import logging
import re
import sqlite3
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import date, timedelta
from itertools import combinations, product
from typing import Literal
from uuid import uuid4

from langgraph.config import get_stream_writer

from app.agent.course_area_plan import MAX_RECENT_AREAS, plan_course_areas
from app.agent.course_drafting import (
    MIN_DAILY_DRAFT_BUDGET_SECONDS,
    _recoverable_draft,
    draft_candidates,
)
from app.agent.course_state import (
    Candidate,
    CourseGenerationError,
    CourseState,
    DraftDay,
    PartialDraftError,
    TransportEstimate,
    Visit,
)
from app.agent.tools.verified_maps import (
    Destination,
    MapsProviderError,
    VerifiedMapsProvider,
    VerifiedPlace,
)
from app.core.config import settings
from app.core.request_logging import mark_stage
from app.schemas.course import (
    CourseSchema,
    DayItinerarySchema,
    ItinerarySchema,
    StopSchema,
)
from app.services.course_anchor_selection import (
    ResolvedCourseAnchors,
    resolve_course_anchors,
)
from app.services.course_budget import (
    budget_guidance,
    budget_rank,
    course_cost,
    daily_place_budget,
)
from app.services.course_candidate_batches import (
    ScopedCandidateQueryKey,
    candidate_query_key,
)
from app.services.course_display_diagnostics import DisplayDiagnostics
from app.services.course_diversity import normalize_place_name
from app.services.course_history import CourseHistory, history_key
from app.services.course_localization import progress_message
from app.services.course_meal_diagnostics import MealCheck, current_meal
from app.services.course_place_copy import write_place_copy
from app.services.course_planning import (
    _canonical_id,
    _choose_disjoint_plans,
    _diversity_rank,
    _limit_day_plans,
    _meal_rank,
    _pace_limit,
    _required_role,
    _selection_metadata,
)
from app.services.course_tags import verified_course_tags

logger = logging.getLogger(__name__)
MAX_DRAFT_ROUNDS = 3
MAX_MEAL_REFILLS = 2
MEALS = ("lunch", "dinner")
MAX_DAY_OPTIONS = 12
FINALIZATION_RESERVE_SECONDS = 2.0
REQUIRED_ROLES = {"none": 3, "lunch": 1, "dinner": 1}
ROLE_LABELS = {"none": "관광·체험 명소", "lunch": "점심 식당", "dinner": "저녁 식당"}


def _transport_estimates(state: CourseState) -> tuple[TransportEstimate | None, TransportEstimate | None]:
    estimates = state.get("travel_estimates", {})
    first = estimates.get(0)
    last = estimates.get(state["request"].tripCondition.totalDays - 1)
    return (first.arrival_transport if first else None, last.departure_transport if last else None)


def _travel_amounts(state: CourseState) -> tuple[tuple[int | None, int | None], tuple[int | None, ...]]:
    """Read each endpoint or night's estimate once, keeping missing amounts distinct from zero."""
    arrival, departure = _transport_estimates(state)

    def leg_cost(leg: TransportEstimate | None) -> int | None:
        if leg is None:
            return None
        return 0 if leg.mode == "none" else leg.cost_krw

    estimates = state.get("travel_estimates", {})
    nights = state["request"].tripCondition.totalDays - 1
    return (leg_cost(arrival), leg_cost(departure)), tuple(
        estimate.lodging_cost if (estimate := estimates.get(index)) else None
        for index in range(nights)
    )


def _estimated_travel_cost(state: CourseState) -> int:
    transport, lodging = _travel_amounts(state)
    return sum(amount or 0 for amount in (*transport, *lodging))


def _progress(key: str, *, language: str = "ko") -> None:
    get_stream_writer()(
        {"step": "GENERATING_ROUTE", "message": progress_message(language, key)}
    )


def _anchor_stop(place: VerifiedPlace, minutes: int, cost: int) -> StopSchema:
    """Create an independent stop even when several dates share a place."""
    return StopSchema(
        sequence=1, stayMinutes=minutes, reason="", memo="", cost=cost,
        place=place.place.model_copy(deep=True),
    )


async def _parallel[Item, Result](
    items: list[Item],
    operation: Callable[[Item], Awaitable[Result]],
    *,
    deadline: float | None,
) -> list[Result | BaseException]:
    """Retain resolved lookups at the cutoff and always join cancelled children."""
    if not items:
        return []
    semaphore = asyncio.Semaphore(max(1, min(settings.COURSE_MAPS_CONCURRENCY, 8)))

    async def run(item: Item) -> Result:
        async with semaphore:
            return await operation(item)

    tasks = [asyncio.create_task(run(item)) for item in items]
    try:
        pending = set()
        if deadline is not None:
            remaining = max(0.0, deadline - asyncio.get_running_loop().time())
            _, pending = await asyncio.wait(tasks, timeout=remaining)
            for task in pending:
                task.cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        return [
            TimeoutError("Text Search lookup reached the course cutoff")
            if task in pending
            else result
            for task, result in zip(tasks, results, strict=True)
        ]
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def _visit_id(visit: Visit) -> str:
    return _canonical_id(visit[1].place.placeId)


def _day_destination(state: CourseState, index: int, candidate: Candidate | None = None) -> Destination:
    """Scope ordinary venues to the planned neighborhood without narrowing anchors."""
    scopes = state.get("day_search_destinations")
    destination = scopes[index] if scopes else state["destination"]
    # New alternatives on the second meal refill may be just outside the
    # original neighborhood. Preserve the base city, region and country.
    if candidate and candidate.meal in MEALS and state.get("meal_refills", {}).get(index) == MAX_MEAL_REFILLS:
        return replace(destination, neighborhood="")
    plan = state.get("area_plan")
    if plan and plan[index].neighborhood:
        return replace(destination, neighborhood=plan[index].neighborhood)
    return destination


def _scoped_query_key(candidate: Candidate, destination: Destination) -> ScopedCandidateQueryKey:
    """Keep identical venue names in different neighborhoods independent."""
    return destination.city_name.casefold(), destination.neighborhood.casefold(), candidate_query_key(candidate)


def _role(visit: Visit) -> str | None:
    return _required_role(*visit)


def _missing_roles(visits: list[Visit]) -> dict[str, int]:
    counts = Counter(map(_role, visits))
    return {
        role: count - counts[role]
        for role, count in REQUIRED_ROLES.items()
        if counts[role] < count
    }


def _ordered_visits(source: list[Visit], chosen: list[Visit]) -> list[Visit]:
    """Keep proposal order and put any newly filled lunch before dinner."""
    order = {}
    for index, visit in enumerate(source):
        order.setdefault(_visit_id(visit), index)
    result = sorted(chosen, key=lambda visit: order[_visit_id(visit)])
    lunch = next(
        (index for index, visit in enumerate(result) if _role(visit) == "lunch"), None
    )
    dinner = next(
        (index for index, visit in enumerate(result) if _role(visit) == "dinner"), None
    )
    if lunch is not None and dinner is not None and lunch >= dinner - 1:
        # A refill is appended to the retained visits. Leave an intervening
        # attraction when moving the new lunch ahead of dinner.
        meal = result.pop(lunch)
        if lunch < dinner:
            dinner -= 1
        before = [i for i in range(dinner) if _role(result[i]) == "none"]
        result.insert(before[-1] if len(before) >= 2 else dinner, meal)
    return result


def _complete_options(
    retained: list[Visit],
    available: list[Visit],
    recent_profiles: list[dict],
    allowance: float,
) -> list[list[Visit]]:
    """Rank complete ID-disjoint days while retaining their already selected visits."""
    missing = _missing_roles(retained)
    source = [*retained, *available]
    options = []
    choices = [
        list(
            combinations([visit for visit in available if _role(visit) == role], count)
        )
        for role, count in missing.items()
    ]
    for additions in product(*choices):
        selected = [*retained, *(visit for group in additions for visit in group)]
        if len({_visit_id(visit) for visit in selected}) == len(selected):
            options.append(_ordered_visits(source, selected))
    ranked = sorted(
        options,
        key=lambda selected: (
            _meal_rank(selected),
            budget_rank(selected, allowance),
            _diversity_rank(selected, recent_profiles),
        ),
    )
    return _limit_day_plans(ranked, MAX_DAY_OPTIONS)


def _partial_day(
    retained: list[Visit], available: list[Visit], used: set[str]
) -> list[Visit]:
    """Keep available required slots when a date still needs replacements."""
    missing = _missing_roles(retained)
    source = [*retained, *available]
    # A missing sight must not let the first lunch take the only dinner ID.
    choices = [
        [v for v in available if _role(v) == role and _visit_id(v) not in used] + [None]
        for role in ("lunch", "dinner") if role in missing
    ]
    meals = (tuple(v for v in pair if v is not None) for pair in product(*choices))
    best = min(
        (pair for pair in meals if len({_visit_id(v) for v in pair}) == len(pair)),
        key=lambda pair: (-len(pair), _meal_rank(pair)),
    )
    retained.extend(best)
    used.update(_visit_id(v) for v in best)
    missing = _missing_roles(retained)
    for candidate in available:
        role = _role(candidate)
        identifier = _visit_id(candidate)
        if missing.get(role, 0) and identifier not in used:
            retained.append(candidate)
            used.add(identifier)
            missing[role] -= 1
    return _ordered_visits(source, retained)


def _lookup_failure(error: Exception) -> str:
    """Return a fixed diagnostic label, never provider messages or query text."""
    if isinstance(error, MapsProviderError) and error.reason in {
        "not_found", "both_names_not_found", "local_name_not_found", "display_name_not_found",
        "place_id_mismatch", "ambiguous_match", "maps_timeout",
    }:
        return error.reason
    if isinstance(error, TimeoutError):
        return "maps_timeout"
    return "maps_api_error"


def _meal_names(candidate: Candidate) -> set[str]:
    """Identify repeated restaurant proposals across transliterations and spacing changes."""
    return {normalize_place_name(text) for text in (candidate.name, candidate.display_name)} - {""}


class CourseGraphNodes:
    """Implement nodes using injected boundaries and request-local graph state.

    Args:
        provider: Text Search place identity boundary.
        history: Recent course storage boundary.

    Each node returns partial CourseState updates.
    """

    def __init__(
        self,
        provider: VerifiedMapsProvider,
        history: CourseHistory,
    ) -> None:
        self.provider = provider
        self.history = history

    async def prepare(self, state: CourseState) -> dict:
        """Normalize the destination and load optional course history."""
        request = state["request"]
        mark_stage("prepare")
        _progress("prepare", language=request.language)
        destination = await self.provider.resolve_destination(
            request.tripCondition.destinationCountry,
            request.tripCondition.destinationCity,
        )
        try:
            async with asyncio.timeout(1.0):
                profiles = await self.history.recent_profiles(history_key(request))
        except OSError, sqlite3.Error, TimeoutError:
            logger.warning("Course history read unavailable")
            profiles = []
        return {
            "destination": destination,
            "recent_profiles": profiles,
            "drafts": {},
            "meal_refills": {},
            "rejected_meals": {},
            "selected_by_day": {},
            "completed_days": set(),
            "place_cache": {},
            "planning_seed": uuid4().hex[:12],
            "attempt": 0,
        }

    async def plan_areas(self, state: CourseState) -> dict:
        """Set a complete geography plan once, before any daily generation."""
        request, destination = state["request"], state["destination"]
        mark_stage("plan_areas")
        _progress("plan_areas", language=request.language)
        plan = await plan_course_areas(
            request, destination,
            recent_areas=self._recent_areas(state), deadline=state.get("deadline"),
        )
        update = {"area_plan": plan}
        region = destination.city_name or request.tripCondition.destinationCity
        if any(normalize_place_name(area.base_city) != normalize_place_name(region) for area in plan):
            update["day_search_destinations"] = tuple(
                replace(destination, city_name=area.base_city, search_region_name=region)
                for area in plan
            )
        return update

    async def draft(self, state: CourseState) -> dict:
        """Generate only incomplete dates and retain model successes after partial failure."""
        request = state["request"]
        mark_stage("draft", draft_round=state["attempt"] + 1)
        _progress("draft", language=request.language)
        selected = state["selected_by_day"]
        completed = state["completed_days"]
        pending = [
            index
            for index in range(request.tripCondition.totalDays)
            if index not in completed
        ]
        deadline = state.get("deadline")
        if deadline is not None:
            deadline -= FINALIZATION_RESERVE_SECONDS
        kwargs = {}
        # A day that failed before returning any draft still needs its first proposal.
        refill_days = {
            index for index in pending
            if index in state["drafts"] and set(MEALS).intersection(_missing_roles(selected.get(index, [])))
        }
        meal_refills = dict(state.get("meal_refills", {}))
        if refill_days:
            kwargs["meal_refill_days"] = refill_days
            for index in refill_days:
                meal_refills[index] = meal_refills.get(index, 0) + 1
        if state["attempt"]:
            used_ids = {_visit_id(visit) for visits in selected.values() for visit in visits}
            kwargs["day_feedback"] = {
                index: self._missing_day_feedback(
                    selected.get(index, []),
                    state["drafts"].get(index, []),
                    state["place_cache"],
                    _day_destination(state, index),
                    used_ids,
                    final_round=state["attempt"] == MAX_DRAFT_ROUNDS - 1,
                    refill=meal_refills[index] if index in refill_days else 0,
                    rejected_meals=state.get("rejected_meals", {}).get(index, []),
                )
                for index in pending if index in state["drafts"]
            }
        anchors = dict(state.get("anchor_candidates", {}))
        travel_estimates = dict(state.get("travel_estimates", {}))
        existing = {}
        for index in completed:
            day = DraftDay(candidates=[candidate for candidate, _ in selected[index]])
            if index in anchors:
                day.anchor_candidates = anchors[index]
            if index in travel_estimates:
                day.travel_estimate = travel_estimates[index]
            existing[index] = day
        # Completed days are already included in draft_candidates via existing_days.
        previous = {candidate.name for index in pending for candidate, _ in selected.get(index, [])}
        feedback = budget_guidance(request, _estimated_travel_cost(state))
        if previous:
            feedback += (
                "\n이미 선택한 장소는 다른 슬롯으로 다시 제안하지 마세요: "
                + ", ".join(sorted(previous))
            )
        drafts = dict(state["drafts"])
        if "planning_seed" in state:
            kwargs["planning_seed"] = state["planning_seed"]
        try:
            result = await draft_candidates(
                request,
                feedback=feedback,
                pending_days=pending,
                existing_days=existing,
                deadline=deadline,
                existing_anchors=anchors,
                existing_travel_estimates=travel_estimates,
                area_plan=state.get("area_plan"),
                **kwargs,
            )
        except PartialDraftError as error:
            new_days = error.days
        except Exception as error:
            if not _recoverable_draft(error):
                raise
            new_days = {}
        else:
            new_days = (
                dict(enumerate(result.days))
                if len(result.days) == request.tripCondition.totalDays
                else {}
            )
        checks = {}
        for index in pending:
            day = new_days.get(index)
            retry_slots = _missing_roles(selected.get(index, []))
            for meal in MEALS:
                if meal in retry_slots:
                    check = MealCheck(draft_failed=day is None)
                    if day and (invalid := day.invalid_meal_counts.get(meal)):
                        check.rejections["invalid_meal_category"] = invalid
                    checks[index, meal] = check
            if day is None and index not in drafts:
                # A failed initial request has no proposals to supplement yet.
                continue
            proposals = {}
            if day is not None:
                anchors[index] = day.anchor_candidates
                travel_estimates[index] = day.travel_estimate
                rejected_names = {
                    name for old in state.get("rejected_meals", {}).get(index, [])
                    for name in _meal_names(old)
                }
                for candidate in day.candidates:
                    key = candidate_query_key(candidate)
                    if candidate.meal in MEALS:
                        check = checks.get((index, candidate.meal))
                        if check is None:
                            continue
                        if key in proposals or rejected_names.intersection(_meal_names(candidate)):
                            check.rejections["repeated_candidate"] += 1
                            continue
                    proposals[key] = candidate
            for candidate in drafts.get(index, []):
                previous_key = _scoped_query_key(candidate, _day_destination(state, index, candidate))
                key = candidate_query_key(candidate)
                role = _required_role(candidate)
                if (
                    role is not None and retry_slots.get(role, 0)
                    and previous_key not in state["place_cache"]
                    and key not in proposals
                ):
                    # Retain a transient lookup even when the model call failed.
                    proposals[key] = candidate
                    retry_slots[role] -= 1
            drafts[index] = list(proposals.values())
        return {
            "drafts": drafts,
            "anchor_candidates": anchors,
            "travel_estimates": travel_estimates,
            "attempt": state["attempt"] + 1,
            "meal_refills": meal_refills,
            "meal_checks": checks,
        }

    @staticmethod
    def _missing_day_feedback(
        selected: list[Visit],
        draft: list[Candidate],
        cache: dict[ScopedCandidateQueryKey, VerifiedPlace | None],
        destination: Destination,
        used_ids: set[str],
        *,
        final_round: bool,
        refill: int,
        rejected_meals: list[Candidate],
    ) -> str:
        """Ask for fresh alternatives and explicitly exclude failed search labels."""
        deficits = _missing_roles(selected)
        meal_count = 4 if refill == MAX_MEAL_REFILLS else 3
        missing = ", ".join(
            f"{ROLE_LABELS[role]} {count}곳 부족 → 후보 {count + 1 if role == 'none' else meal_count}곳"
            for role, count in deficits.items()
        )
        notes = [f"보충 요청: {missing}. 이 역할의 새 후보만 반환하세요."]
        if refill and set(MEALS).intersection(deficits):
            notes.append("끼니별로 서로 다른 상호를 고르고, 현지 공식명과 한글 표기로 같은 지점을 쉽게 찾을 수 있는 유명 식당을 우선하세요.")
            if refill == MAX_MEAL_REFILLS:
                notes.append("체인점도 정확한 지점명을 아는 곳을 적극 활용하세요.")
        rejected = [
            " / ".join(dict.fromkeys(filter(None, (candidate.name, candidate.display_name))))
            for candidate in rejected_meals if refill
        ]
        duplicates = []
        kept = {_scoped_query_key(candidate, destination) for candidate, _ in selected}
        for candidate in draft:
            if _required_role(candidate) not in deficits:
                continue
            key = _scoped_query_key(candidate, destination)
            if key in kept or key not in cache:
                continue
            place = cache[key]
            if candidate.meal in MEALS:
                continue  # Included in the cumulative rejection list above.
            if place is None:
                rejected.append(" / ".join(dict.fromkeys(filter(None, (candidate.name, candidate.display_name)))))
            elif _canonical_id(place.place.placeId) in used_ids:
                duplicates.append(candidate.name)
        if rejected:
            notes.append(f"지도 검색에 실패한 장소 목록(중복 포함, 재제안 금지): {', '.join(rejected)}. "
                         "위 장소를 번역하거나 띄어쓰기·지점명만 바꿔 다시 제안하지 마세요. "
                         "반환 전에 두 이름을 모두 대조해 겹치는 후보를 다른 업체로 교체하세요.")
        if duplicates:
            notes.append(f"이미 선택된 장소와 ID가 같으니 다른 장소를 고르세요: {', '.join(duplicates)}.")
        if final_round and (not refill or refill == MAX_MEAL_REFILLS):
            notes.append("마지막 보충은 같은 거점 도시에서 기존 동선과 가까운 인접 동네까지 허용합니다.")
        return " ".join(notes)

    async def verify_places(self, state: CourseState) -> dict:
        """Resolve only unfinished slots and preserve each committed date."""
        request = state["request"]
        mark_stage("verify_places")
        _progress("verify_places", language=request.language)
        selected = {
            index: list(visits) for index, visits in state["selected_by_day"].items()
        }
        completed = set(state["completed_days"])
        cache = dict(state["place_cache"])
        used = {_visit_id(visit) for visits in selected.values() for visit in visits}
        rejected = {index: list(items) for index, items in state.get("rejected_meals", {}).items()}
        checks = {
            slot: replace(check, rejections=check.rejections.copy(), matches=Counter())
            for slot, check in state["meal_checks"].items()
        }
        previous = {
            _scoped_query_key(candidate, _day_destination(state, index, candidate))
            for index, visits in selected.items()
            for candidate, _ in visits
        }

        candidates: dict[int, dict[ScopedCandidateQueryKey, Candidate]] = {}
        queries: dict[ScopedCandidateQueryKey, tuple[Candidate, Destination, MealCheck | None]] = {}
        for index, draft in sorted(state["drafts"].items()):
            if index in completed:
                continue
            missing = _missing_roles(selected.get(index, []))
            candidates[index] = {}
            for candidate in draft:
                if state["attempt"] > 1 and _required_role(candidate) not in missing:
                    continue
                scope = _day_destination(state, index, candidate)
                key = _scoped_query_key(candidate, scope)
                check = checks.get((index, candidate.meal))
                if key in previous:
                    if check:
                        check.rejections["duplicate_place_id"] += 1
                        rejected.setdefault(index, []).append(candidate)
                    continue
                candidates[index][key] = candidate
                if key not in cache:
                    # A shared HTTP request is attributed to the first requesting slot.
                    queries.setdefault(key, (candidate, scope, check))

        async def lookup(query: tuple[Candidate, Destination, MealCheck | None]) -> VerifiedPlace:
            candidate, scope, check = query
            token = current_meal.set(check)
            try:
                return await self.provider.search(candidate, scope)
            finally:
                current_meal.reset(token)

        deadline = state.get("deadline")
        results = await _parallel(
            list(queries.values()),
            lookup,
            deadline=deadline - FINALIZATION_RESERVE_SECONDS
            if deadline is not None
            else None,
        )
        errors = {
            key: _lookup_failure(result)
            for key, result in zip(queries, results, strict=True) if isinstance(result, Exception)
        }
        if errors:
            logger.info("Some place lookups failed", extra={
                "event": "course_lookup_failures", "lookup_failures": dict(Counter(errors.values())),
            })
        for key, result in zip(queries, results, strict=True):
            if isinstance(result, VerifiedPlace):
                identifier = _canonical_id(result.place.placeId)
                cache[key] = result if re.fullmatch(r"[A-Za-z0-9_-]+", identifier) else None
            elif isinstance(result, MapsProviderError):
                if result.kind in {"unauthorized", "invalid"}:
                    raise result
                if not result.transient:
                    cache[key] = None
            elif isinstance(result, ValueError):
                cache[key] = None
            elif isinstance(result, TimeoutError):
                continue
            elif isinstance(result, BaseException):
                raise result

        pools = {
            index: [
                (candidate, venue)
                for key, candidate in proposals.items()
                if (venue := cache.get(key)) is not None
                and _canonical_id(venue.place.placeId) not in used
            ]
            for index, proposals in candidates.items()
        }
        recent = {
            _canonical_id(identifier)
            for profile in state["recent_profiles"]
            for identifier in profile["place_ids"]
        }
        allowance = daily_place_budget(request, _estimated_travel_cost(state))
        options = {
            index: _complete_options(
                selected.get(index, []),
                pool,
                state["recent_profiles"],
                allowance,
            )
            for index, pool in pools.items()
        }
        assigned = _choose_disjoint_plans(
            {index: plans for index, plans in options.items() if plans}, set()
        )
        used.update(_visit_id(visit) for day in assigned.values() for visit in day)
        for index, pool in pools.items():
            if index not in assigned:
                selected[index] = _partial_day(selected.get(index, []), pool, used)

        for index, visits in assigned.items():
            # Fill the optional pace target after every date has reserved its
            # required matches. Extra visits cannot displace a retained slot.
            previous_day = selected.get(index, [])
            pool = pools[index]
            total = sum(candidate.cost for candidate, _ in visits)
            for visit in pool:
                candidate = visit[0]
                identifier = _visit_id(visit)
                if len(visits) >= _pace_limit(request):
                    break
                if (
                    identifier not in used
                    and identifier not in recent
                    and candidate.meal in {"none", "breakfast"}
                    and (candidate.cost == 0 or total + candidate.cost <= allowance)
                ):
                    visits.append(visit)
                    used.add(identifier)
                    total += candidate.cost
            selected[index] = _ordered_visits([*previous_day, *pool], visits)
        # Count cross-date conflicts only after all required IDs are assigned.
        for index, proposals in candidates.items():
            seen = set()
            chosen = {candidate_query_key(candidate) for candidate, _ in selected.get(index, [])}
            for key, candidate in proposals.items():
                check = checks.get((index, candidate.meal))
                if check is None:
                    continue
                venue = cache.get(key)
                if venue is None:
                    check.rejections[errors.get(key, "not_found")] += 1
                    if key in cache:
                        rejected.setdefault(index, []).append(candidate)
                    continue
                identifier = _canonical_id(venue.place.placeId)
                if candidate_query_key(candidate) not in chosen and (identifier in used or identifier in seen):
                    check.rejections["duplicate_place_id"] += 1
                    rejected.setdefault(index, []).append(candidate)
                else:
                    check.matches[venue.match_kind] += 1
                seen.add(identifier)
        completed.update(
            index for index, visits in selected.items() if not _missing_roles(visits)
        )
        return {
            "selected_by_day": selected,
            "completed_days": completed,
            "place_cache": cache,
            "rejected_meals": rejected,
            "meal_checks": checks,
        }

    async def after_places(
        self, state: CourseState
    ) -> Literal["draft", "resolve_anchors"]:
        """Continue only unfinished dates or accept a viable shorter itinerary."""
        mark_stage("after_places")
        days = state["request"].tripCondition.totalDays
        remaining = state.get("deadline", float("inf")) - asyncio.get_running_loop().time()
        can_retry = state["attempt"] < MAX_DRAFT_ROUNDS and remaining >= (
            MIN_DAILY_DRAFT_BUDGET_SECONDS + FINALIZATION_RESERVE_SECONDS
        )
        exhausted = {
            index for index, count in state["meal_refills"].items()
            if count >= MAX_MEAL_REFILLS
            and set(MEALS).intersection(_missing_roles(state["selected_by_day"].get(index, [])))
        }
        for (index, meal), check in state["meal_checks"].items():
            match = next((
                venue.match_kind for candidate, venue in state["selected_by_day"].get(index, [])
                if _required_role(candidate, venue) == meal
            ), None)
            if match:
                action = "selected"
            elif index in exhausted:
                action = "exhausted"
            else:
                action = "refill" if can_retry and not exhausted else "stop"
            check.log(
                total_days=days, day=index + 1, meal=meal, draft_round=state["attempt"],
                selected_match=match, next_action=action,
            )
        if len(state["completed_days"]) == days:
            return "resolve_anchors"

        def shortage(message: str, code: str) -> CourseGenerationError:
            slots = []
            for day in range(days):
                missing = _missing_roles(state["selected_by_day"].get(day, []))
                if "none" in missing:
                    missing["sightseeing"] = missing.pop("none")
                if missing:
                    slots.append({"day": day + 1, **missing})
            return CourseGenerationError(message, code=code, missing_slots=slots)

        if exhausted:
            raise shortage(f"{min(exhausted) + 1}일차의 식사 장소를 보충 후에도 확인하지 못했습니다.", "meal_refill_exhausted")
        if can_retry:
            return "draft"
        selected = state["selected_by_day"]
        if all(
            {"none", "lunch", "dinner"} <= set(map(_role, selected.get(index, [])))
            for index in range(days)
        ):
            return "resolve_anchors"
        raise shortage(
            "일부 날짜에 방문할 장소와 식사 장소를 확보하지 못했습니다.", "insufficient_places"
        )

    async def finalize(self, state: CourseState) -> dict:
        """Assemble daily visits and verified anchors and record optional history.

        Args:
            state: Selected visits, optional anchors, and whole-trip estimates.
        Returns:
            Course with the travel estimates counted once, including when an
            optional anchor could not be identified for display.
        """
        request = state["request"]
        mark_stage("finalize")
        _progress("finalize", language=request.language)
        trip = request.tripCondition
        days = []
        selected = [state["selected_by_day"][index] for index in range(trip.totalDays)]
        start = date.fromisoformat(trip.startDate)
        if len(state["completed_days"]) < trip.totalDays:
            _progress("fewer_visits", language=request.language)
        for index, visits in enumerate(selected):
            visits = _ordered_visits(visits, visits)
            stops = [
                StopSchema(
                    sequence=sequence,
                    stayMinutes=candidate.stay_minutes,
                    reason="",
                    memo="",
                    cost=candidate.cost,
                    place=venue.for_candidate(candidate).place,
                )
                for sequence, (candidate, venue) in enumerate(visits, start=1)
            ]
            days.append(
                DayItinerarySchema(
                    day=index + 1,
                    date=(start + timedelta(days=index)).isoformat(),
                    stops=stops,
                )
            )
        (arrival_cost, departure_cost), lodging_costs = _travel_amounts(state)
        total_cost = course_cost(days) + sum(amount or 0 for amount in (arrival_cost, departure_cost, *lodging_costs))
        tags = verified_course_tags(days)
        anchors = state.get("anchor_selection", ResolvedCourseAnchors())
        visit_ids = {_visit_id(visit) for visits in selected for visit in visits}
        arrival, departure = anchors.arrival_airport, anchors.departure_airport
        if arrival is not None and _canonical_id(arrival.place.placeId) not in visit_ids:
            days[0].stops.insert(0, _anchor_stop(arrival, 60, arrival_cost or 0))
        if departure is not None and _canonical_id(departure.place.placeId) not in visit_ids:
            days[-1].stops.append(_anchor_stop(departure, 120, departure_cost or 0))
        excluded_ids = visit_ids | {
            _canonical_id(airport.place.placeId)
            for airport in (arrival, departure) if airport is not None
        }
        for index, cost in enumerate(lodging_costs):
            lodging = anchors.lodgings.get(index)
            if lodging is not None and _canonical_id(lodging.place.placeId) not in excluded_ids:
                days[index].stops.append(_anchor_stop(lodging, 30, cost or 0))
        for day in days:
            for sequence, stop in enumerate(day.stops, start=1):
                stop.sequence = sequence
        course = CourseSchema(
            title=f"{trip.destinationCity} {trip.totalDays}일 여행",
            destinationCountry=trip.destinationCountry,
            destinationCity=trip.destinationCity,
            startDate=trip.startDate,
            totalDays=trip.totalDays,
            totalCost=total_cost,
            tags=tags,
            itinerary=ItinerarySchema(days=days),
        )
        try:
            remaining = (
                state.get("deadline", float("inf")) - asyncio.get_running_loop().time()
            )
            async with asyncio.timeout(min(1.0, max(0.0, remaining - 1.0))):
                novel = await self.history.record_if_novel(
                    history_key(request),
                    {visit[1].place.placeId for day in selected for visit in day},
                    metadata=_selection_metadata(selected, state.get("area_plan", ())),
                )
            if not novel:
                _progress("repeated_supplemental", language=request.language)
        except OSError, sqlite3.Error, TimeoutError:
            logger.warning("Course history write unavailable")
            _progress("history_unavailable", language=request.language)
        return {"course": course}

    async def resolve_anchors(self, state: CourseState) -> dict:
        """Resolve proposed airport endpoints and nightly stays through Text Search."""
        request = state["request"]
        mark_stage("resolve_anchors")
        _progress("anchors", language=request.language)
        candidates = state.get("anchor_candidates", {})
        first = candidates.get(0)
        last = candidates.get(request.tripCondition.totalDays - 1)
        arrival, departure = _transport_estimates(state)
        arrival_required = arrival.mode == "air" if arrival is not None else bool(first and first.arrival_airports)
        departure_required = departure.mode == "air" if departure is not None else bool(last and last.departure_airports)
        selection = await resolve_course_anchors(
            request,
            state["destination"],
            candidates,
            self.provider,
            arrival_airport_required=arrival_required,
            departure_airport_required=departure_required,
            day_destinations=state.get("day_search_destinations"),
            deadline=state.get("deadline", float("inf")) - FINALIZATION_RESERVE_SECONDS,
        )
        if (arrival_required and selection.arrival_airport is None) or (
            departure_required and selection.departure_airport is None
        ):
            _progress("airports_unavailable", language=request.language)
        if len(selection.lodgings) < request.tripCondition.totalDays - 1:
            _progress("lodging_unavailable", language=request.language)
        return {"anchor_selection": selection}

    async def generate_place_copy(self, state: CourseState) -> dict:
        """Write/review visit copy with the remaining request time and diagnostics.

        Args:
            state: Verified course with display names, preferences and request deadline.
        Returns:
            Course and internal place-copy outcome.
            Only approved visit pairs change; finalization keeps a one-second reserve.
        Raises:
            asyncio.CancelledError: Caller cancellation propagates after cleanup.
        """
        request = state["request"]
        mark_stage("generate_place_copy")
        _progress("generate_place_copy", language=request.language)
        report = DisplayDiagnostics("place_copy")
        now = asyncio.get_running_loop().time()
        copy_deadline = state.get("deadline", now + settings.COURSE_TIMEOUT_SECONDS)
        course = await write_place_copy(
            request,
            state["course"],
            timeout_seconds=max(0.0, copy_deadline - now - 1.0),
            diagnostics=report,
        )
        return {
            "course": course,
            "display_diagnostics": {"place_copy": report.snapshot()},
        }

    async def finalize_course(self, state: CourseState) -> dict:
        """Disclose estimated and missing travel amounts and return the course."""
        mark_stage("finalize_course")
        request, course = state["request"], state["course"]
        transport, lodging = _travel_amounts(state)
        estimate_groups = (("transport", transport), ("lodging", lodging))
        estimated = tuple(name for name, amounts in estimate_groups if any(amounts))
        missing = tuple(name for name, amounts in estimate_groups if None in amounts)
        for key, items in (("quote_estimated", estimated), ("quote_missing", missing)):
            if items:
                get_stream_writer()({
                    "step": "GENERATING_ROUTE",
                    "message": progress_message(request.language, key, items=items),
                })
        if course.totalCost > request.tripCondition.budget:
            get_stream_writer()(
                {
                    "step": "GENERATING_ROUTE",
                    "message": progress_message(
                        request.language,
                        "budget_over",
                        total=course.totalCost,
                        budget=request.tripCondition.budget,
                    ),
                }
            )
        logger.info(
            "Travel cost summary: transport_legs_krw=%s lodging_nights_krw=%s total_cost_krw=%d budget_krw=%s",
            transport,
            lodging,
            course.totalCost,
            request.tripCondition.budget,
        )
        return {"course": course}

    @staticmethod
    def _recent_areas(state: CourseState) -> list[str]:
        """Keep the first occurrence of each neighborhood in newest-first history."""
        areas = dict.fromkeys(
            area for profile in state["recent_profiles"] for area in profile.get("areas", [])
        )
        return list(areas)[:MAX_RECENT_AREAS]
