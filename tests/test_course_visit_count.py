"""Exercise proposal recovery through the ID-only course graph."""

from collections import Counter
from datetime import date, timedelta

import pytest

from app.agent.course_graph import build_course_graph
from app.agent.course_state import (
    Candidate,
    CourseGenerationError,
    DraftDay,
    PartialDraftError,
)
from app.agent.tools.verified_maps import MapsProviderError, VerifiedPlace
from app.services.course_history import history_key
from tests.test_course_contract_v2 import add_second_day
from tests.test_course_graph import graph_dependencies as _graph_dependencies
from tests.test_course_graph import request_data as _request_data

graph_dependencies = _graph_dependencies
request_data = _request_data


@pytest.mark.asyncio
async def test_partial_day_reserves_distinct_meals_before_requesting_missing_sights(request_data, graph_dependencies):
    provider, history, llm, draft, places = graph_dependencies
    candidates = draft.days[0].candidates
    lunch, dinner = candidates[1], candidates[3]
    places[lunch.name] = places[dinner.name]
    spare = lunch.model_copy(update={'name': '다른 점심'})
    places[spare.name] = VerifiedPlace(places[dinner.name].place.model_copy(
        update={'placeId': 'places/other-lunch', 'placeName': spare.name}
    ))
    partial = DraftDay(candidates=[*candidates[:4], spare])
    recovery = DraftDay(candidates=[candidates[-1]])
    llm.side_effect = [draft.model_copy(update={'days': [day]}) for day in (partial, recovery)]
    result = await build_course_graph(provider, history).ainvoke({'request': request_data})
    assert {c.name for c, _ in result['selected_by_day'][0]} == {
        '미술관', '공원', '역사관', '다른 점심', '저녁식당',
    }
    assert '식당' not in llm.await_args.kwargs['day_feedback'][0]


@pytest.mark.asyncio
async def test_meal_refill_blocks_rejected_names_even_with_respelled_labels(request_data, graph_dependencies):
    provider, history, llm, draft, places = graph_dependencies
    dinner = draft.days[0].candidates[3]
    dinner.name, dinner.display_name = 'Tokyo Sushi', '도쿄 스시'
    new = dinner.model_copy(update={'name': 'Other Sushi', 'display_name': '대안 스시'})
    places[new.name] = places['저녁식당']
    repeated = [
        dinner.model_copy(update={'name': 'TokyoSushi', 'display_name': '도쿄스시'}),
        dinner.model_copy(update={'name': '도쿄 스시', 'display_name': 'Tokyo Sushi'}),
    ]
    replacement = DraftDay(candidates=[*repeated, new])
    llm.side_effect = [draft, draft.model_copy(update={'days': [replacement]})]

    async def search(candidate, destination):
        if candidate is dinner or candidate in repeated:
            raise MapsProviderError('not_found')
        return places[candidate.name]

    provider.search.side_effect = search
    result = await build_course_graph(provider, history).ainvoke({'request': request_data})
    assert [c.name for c, _ in result['selected_by_day'][0] if c.meal == 'dinner'] == [new.name]
    assert [c.args[0].name for c in provider.search.await_args_list if c.args[0].meal == 'dinner'] == [
        dinner.name, new.name,
    ]
    feedback = llm.await_args.kwargs['day_feedback'][0]
    assert 'Tokyo Sushi' in feedback and '도쿄 스시' in feedback and '후보 3곳' in feedback


@pytest.mark.asyncio
@pytest.mark.parametrize('initial_failure', ['missing_id', 'missing_id_with_extra', 'partial_draft'])
async def test_recovery_retries_only_incomplete_day_and_preserves_successful_matches(
    request_data, graph_dependencies, initial_failure,
):
    """Retry a single incomplete date while keeping the other date and any resolved slots."""
    provider, history, llm, draft, places = graph_dependencies
    add_second_day(request_data, draft, places)
    day_one, day_two = draft.days
    previous_dinner = next(candidate for candidate in day_two.candidates if candidate.meal == 'dinner')
    replacement = previous_dinner.model_copy(update={'name': '마지막 날 저녁 대안'})
    places[replacement.name] = VerifiedPlace(places[previous_dinner.name].place.model_copy(update={
        'placeId': 'places/dinner-alternative', 'placeName': replacement.name,
    }))
    unmatched = Candidate(name='이미 완성된 날짜의 잘못된 대안', category='CULTURE')
    irrelevant = Candidate(name='이미 채워진 점심 대안', category='FOOD', meal='lunch')
    retry_candidates = [replacement]
    if initial_failure == 'missing_id_with_extra':
        retry_candidates.append(irrelevant)
    if initial_failure == 'partial_draft':
        retry_candidates = [replacement if candidate.meal == 'dinner' else candidate for candidate in day_two.candidates]
    ignored_day = DraftDay(candidates=[unmatched, *day_one.candidates[1:]])
    retry = draft.model_copy(update={'days': [ignored_day, DraftDay(candidates=retry_candidates)]})
    if initial_failure == 'partial_draft':
        initial = PartialDraftError({0: day_one}, {1: TimeoutError('offline delay')})
    else:
        initial = draft
    llm.side_effect = [initial, retry]
    queries = Counter()

    async def search(candidate, destination):
        queries[candidate.name] += 1
        if candidate.name == previous_dinner.name:
            raise MapsProviderError('not_found')
        return places[candidate.name]

    provider.search.side_effect = search
    state = await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0})
    course = state['course']
    wire = course.model_dump(by_alias=True, context={'public_response': True})
    days = wire['itinerary']['days']
    start = date.fromisoformat(request_data.tripCondition.startDate)
    assert [day['date'] for day in days] == [start.isoformat(), (start + timedelta(days=1)).isoformat()]
    assert [day['day'] for day in days] == [1, 2]
    assert [stop['sequence'] for stop in days[0]['stops']] == [1, 2, 3, 4, 5]
    assert {stop['place']['placeId'] for stop in days[0]['stops']} == {
        places[candidate.name].place.placeId.removeprefix('places/') for candidate in day_one.candidates
    }
    assert {stop['place']['placeId'] for stop in days[1]['stops']} == {
        places[candidate.name].place.placeId.removeprefix('places/')
        for candidate in [replacement, *[item for item in day_two.candidates if item.meal != 'dinner']]
    }
    assert llm.await_count == 2
    assert llm.await_args_list[0].kwargs['pending_days'] == [0, 1]
    recovery = llm.await_args_list[1].kwargs
    assert recovery['pending_days'] == [1]
    assert {item.name for item in recovery['existing_days'][0].candidates} == {item.name for item in day_one.candidates}
    if initial_failure != 'partial_draft':
        assert '저녁' in recovery['day_feedback'][1]
        assert queries[previous_dinner.name] == 1
    assert queries[replacement.name] == 1
    assert irrelevant.name not in queries and unmatched.name not in queries
    assert all(queries[candidate.name] == 1 for day in draft.days
               for candidate in day.candidates if candidate.name != previous_dinner.name)
    provider.route.assert_not_awaited()


@pytest.mark.asyncio
async def test_optional_venue_cannot_use_a_missing_attractions_retry(request_data, graph_dependencies):
    provider, history, llm, draft, places = graph_dependencies
    cafe = Candidate(name='카페', category='CAFE')
    draft.days[0].candidates.insert(0, cafe)
    unrelated = Candidate(name='야간 바', category='NIGHTLIFE')
    llm.side_effect = [draft, draft.model_copy(update={'days': [DraftDay(candidates=[unrelated])]})]
    queries = Counter()

    async def search(candidate, destination):
        queries[candidate.name] += 1
        if candidate.name in {cafe.name, '미술관'} and queries[candidate.name] == 1:
            raise MapsProviderError('transient')
        return places[candidate.name]

    provider.search.side_effect = search
    result = await build_course_graph(provider, history).ainvoke({'request': request_data})
    assert len(result['course'].itinerary.days[0].stops) == 5
    assert queries[cafe.name] == 1 and queries['미술관'] == 2
    assert unrelated.name not in queries
    feedback = llm.await_args.kwargs['day_feedback'][0]
    assert '명소 1곳 부족' in feedback and '후보 2곳' in feedback
    assert 'ID가 같으니' not in feedback and '인접 동네' not in feedback


@pytest.mark.asyncio
async def test_bounded_recovery_fails_when_no_sightseeing_id_remains(request_data, graph_dependencies):
    """Meal matches alone cannot yield a successful day or a stored core course."""
    provider, history, llm, _, places = graph_dependencies

    async def meals_only(candidate, destination):
        if candidate.meal == 'none':
            raise MapsProviderError('not_found')
        return places[candidate.name]

    provider.search.side_effect = meals_only
    with pytest.raises(CourseGenerationError):
        await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0})
    assert llm.await_count == 3
    refill, last = [call.kwargs['day_feedback'][0] for call in llm.await_args_list[1:]]
    assert '명소 3곳 부족' in refill and '후보 4곳' in refill
    assert '미술관' in refill and '저녁 식당' not in refill
    assert '인접 동네' not in refill and '인접 동네' in last
    assert await history.recent(history_key(request_data)) == []


@pytest.mark.asyncio
@pytest.mark.parametrize('matched_core_visits', [1, 2])
async def test_bounded_recovery_keeps_short_day_with_explicit_note(
    request_data, graph_dependencies, matched_core_visits,
):
    """Keep both meals and available sightseeing matches if recovery cannot reach five stops."""
    provider, history, llm, draft, places = graph_dependencies
    core = [candidate.name for candidate in draft.days[0].candidates if candidate.meal == 'none']
    matched_names = set(core[:matched_core_visits])
    matched_names.update(candidate.name for candidate in draft.days[0].candidates if candidate.meal != 'none')

    async def search(candidate, destination):
        if candidate.name not in matched_names:
            raise MapsProviderError('not_found')
        return places[candidate.name]

    provider.search.side_effect = search
    progress = []
    course = None
    async for mode, update in build_course_graph(provider, history).astream(
        {'request': request_data, 'attempt': 0}, stream_mode=['custom', 'updates'],
    ):
        if mode == 'custom':
            progress.append(update['message'])
        elif 'finalize_course' in update:
            course = update['finalize_course']['course']

    assert course is not None
    stops = course.itinerary.days[0].stops
    assert len(stops) == 2 + matched_core_visits
    assert {stop.place.placeName for stop in stops} == matched_names
    assert llm.await_count == 3
    assert any('방문 수를 줄였습니다' in message for message in progress)
    assert await history.recent(history_key(request_data))
