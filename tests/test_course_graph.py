"""Exercise the actual LangGraph with offline LLM and Maps boundaries."""

import asyncio
from datetime import date
from unittest.mock import AsyncMock

import pytest

from app.agent.tools.verified_maps import InternalPlaceSchema as PlaceSchema
from app.schemas.course import CourseRequestSchema


def discard_legacy_draft_copy(draft, text):
    """Parse a legacy model response through the current candidate contract."""
    from app.agent.course_state import CourseDraft

    raw = draft.model_dump()
    raw['reason'] = text
    for day in raw['days']:
        for candidate in day['candidates']:
            candidate['reason'] = text
    parsed = CourseDraft.model_validate(raw)
    assert 'reason' not in parsed.model_dump()
    assert all('reason' not in candidate.model_dump() for day in parsed.days for candidate in day.candidates)
    draft.days = parsed.days


@pytest.fixture
def request_data():
    return CourseRequestSchema.model_validate({
        'userId': '550e8400-e29b-41d4-a716-446655440000', 'language': 'ko',
        'mbti': 'ENFP',
        'tripCondition': {
            'destinationCountry': '대한민국', 'destinationCity': '서울',
            'startDate': '2026-10-05', 'totalDays': 1, 'budget': 900000,
        },
    })


@pytest.fixture
def graph_dependencies(mocker, tmp_path):
    from app.agent.course_area_plan import DayAreaPlan
    from app.agent.course_state import (
        Candidate,
        CourseDraft,
        DayTravelEstimate,
        DraftDay,
        TransportEstimate,
    )
    from app.agent.tools.verified_maps import Destination, VerifiedPlace
    from app.services.course_history import CourseHistory

    mocker.patch('app.agent.course_nodes.write_place_copy', new_callable=AsyncMock,
                 side_effect=lambda request, course, **kwargs: course)
    mocker.patch(
        'app.agent.course_nodes.plan_course_areas', new_callable=AsyncMock,
        side_effect=lambda request, destination, **kwargs: (
            DayAreaPlan(base_city=destination.city_name or request.tripCondition.destinationCity),
        ) * request.tripCondition.totalDays,
    )
    candidates = [
        Candidate(name='미술관', category='SPOT', stay_minutes=60, reason='문화 체험'),
        Candidate(name='점심식당', category='FOOD', meal='lunch', stay_minutes=60, cost=15000, reason='현지 음식'),
        Candidate(name='공원', category='SPOT', stay_minutes=60, reason='휴식'),
        Candidate(name='저녁식당', category='FOOD', meal='dinner', stay_minutes=60, cost=20000, reason='미식'),
        Candidate(name='역사관', category='SPOT', stay_minutes=60, reason='역사 관람'),
    ]
    no_intercity_travel = TransportEstimate(mode='none')
    draft = CourseDraft(title='서울 문화 미식', days=[DraftDay(
        candidates=candidates,
        travel_estimate=DayTravelEstimate(
            arrival_transport=no_intercity_travel, departure_transport=no_intercity_travel,
        ),
    )])
    llm = mocker.patch('app.agent.course_nodes.draft_candidates', new_callable=AsyncMock, return_value=draft)
    provider = mocker.Mock()
    provider.resolve_destination = AsyncMock(return_value=Destination(country_name='대한민국'))
    places = {
        candidate.name: VerifiedPlace(place=PlaceSchema(
            placeId=f'places/verified-{index}', placeName=candidate.name,
            category=candidate.category,
        ))
        for index, candidate in enumerate(candidates)
    }
    provider.search = AsyncMock(side_effect=lambda candidate, destination: places[candidate.name])
    provider.route = AsyncMock(side_effect=AssertionError('Generation must never request Routes'))
    history = CourseHistory(path=tmp_path / 'history.sqlite3')
    return provider, history, llm, draft, places


@pytest.mark.asyncio
async def test_reviewed_place_copy_survives_graph_completion(
    request_data, graph_dependencies, mocker,
):
    """The graph writes selected final stops once, after all optional attachments."""
    from app.agent.course_graph import build_course_graph

    provider, history, _, draft, places = graph_dependencies
    museum = draft.days[0].candidates[0]
    museum.display_name = '미술관 서울관'

    async def written(request, course, **kwargs):
        assert 25 < kwargs['timeout_seconds'] < 90
        for day in course.itinerary.days:
            for stop in day.stops:
                stop.reason = f'{stop.place.placeName}의 검토된 추천 이유'
                stop.memo = f'{stop.place.placeName}의 검토된 방문 팁'
        return course

    writer = mocker.patch('app.agent.course_nodes.write_place_copy', side_effect=written)
    course = (await build_course_graph(provider, history).ainvoke({
        'request': request_data, 'attempt': 0,
        'deadline': asyncio.get_running_loop().time() + 90,
    }))['course']
    writer.assert_awaited_once()
    first = course.itinerary.days[0].stops[0]
    assert first.place.placeName == museum.display_name
    assert first.reason.startswith(museum.display_name) and first.memo.startswith(museum.display_name)
    assert places[museum.name].place.placeName == museum.name
    for stop in course.itinerary.days[0].stops:
        assert stop.reason.endswith('검토된 추천 이유')
        assert stop.memo.endswith('검토된 방문 팁')


@pytest.mark.asyncio
@pytest.mark.parametrize('remaining, expected_copy_budget', [(160, 159), (2, 1), (0.5, 0)])
async def test_copy_receives_remaining_course_budget_without_fresh_time(
    request_data, graph_dependencies, mocker, monkeypatch, remaining, expected_copy_budget,
):
    from app.agent.course_nodes import CourseGraphNodes

    provider, history, _, _, _ = graph_dependencies
    course = mocker.sentinel.course
    mocker.patch('app.agent.course_nodes._progress')
    writer = mocker.patch('app.agent.course_nodes.write_place_copy', return_value=course)
    loop = asyncio.get_running_loop()
    with monkeypatch.context() as patch:
        patch.setattr(loop, 'time', lambda: 100.0)
        nodes = CourseGraphNodes(provider, history)
        state = {
            'request': request_data, 'course': course, 'deadline': 100.0 + remaining,
        }
        result = await nodes.generate_place_copy(state)
    assert result['course'] is course
    assert set(result['display_diagnostics']) == {'place_copy'}
    assert writer.await_args.kwargs['timeout_seconds'] == expected_copy_budget


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', ['expired', 'unavailable'])
async def test_copy_failure_cannot_restore_unverified_draft_prose(
    request_data, graph_dependencies, mocker, failure,
):
    """Run the real writer failure path with unverified prose in the candidate response."""
    from app.agent.course_graph import build_course_graph
    from app.services.course_place_copy import write_place_copy

    provider, history, _, draft, _ = graph_dependencies
    discard_legacy_draft_copy(draft, '왕실 유물을 무료로 볼 수 있는 옥상 정원')

    async def write_with_budget(request, course, **kwargs):
        if failure == 'expired':
            kwargs['timeout_seconds'] = 0
        return await write_place_copy(request, course, **kwargs)

    mocker.patch('app.agent.course_nodes.write_place_copy', side_effect=write_with_budget)
    gateway = mocker.patch('app.services.course_place_copy.get_abto', side_effect=ValueError('offline writer'))
    course = (await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0}))['course']
    assert len(course.itinerary.days[0].stops) == 5
    assert all(stop.reason == stop.memo == '' for stop in course.itinerary.days[0].stops)
    if failure == 'expired':
        gateway.assert_not_called()
    else:
        gateway.assert_called_once()


@pytest.mark.asyncio
async def test_graph_resolves_ids_and_keeps_order_before_complete(request_data, graph_dependencies):
    from app.agent.course_graph import build_course_graph

    provider, history, llm, _, places = graph_dependencies
    graph = build_course_graph(provider, history)
    updates = [update async for update in graph.astream({'request': request_data, 'attempt': 0}, stream_mode='updates')]
    names = [name for update in updates for name in update]
    assert names.index('draft') < names.index('verify_places') < names.index('finalize')
    assert 'quote_trip' not in names
    assert names.count('plan_areas') == 1
    assert names.index('prepare') < names.index('plan_areas') < names.index('draft')
    result = updates[-1]['finalize_course']['course']
    assert result.totalDays == 1
    assert result.startDate == request_data.tripCondition.startDate
    assert result.destinationCity == '서울'
    stops = result.itinerary.days[0].stops
    assert {stop.place.placeId for stop in stops} == {p.place.placeId for p in places.values()}
    assert [stop.sequence for stop in stops] == list(range(1, len(stops) + 1))
    assert result.itinerary.days[0].date == date(2026, 10, 5).isoformat()
    assert provider.search.await_count == 5
    provider.route.assert_not_awaited()
    llm.assert_awaited_once()
    assert llm.call_args.args[0].mbti == 'ENFP'
    from tests.test_course_api_contract import assert_complete_contract

    assert_complete_contract({'course': result.model_dump(by_alias=True, context={'public_response': True})})


@pytest.mark.asyncio
@pytest.mark.parametrize('kind,status', [('not_found', 404), ('place_data', 200)])
async def test_individual_place_error_preserves_complete_verified_peers(
    request_data, graph_dependencies, kind, status,
):
    """A failed sixth proposal must not discard five feasible verified venues."""
    from app.agent.course_graph import build_course_graph
    from app.agent.course_state import Candidate
    from app.agent.tools.verified_maps import MapsProviderError

    provider, history, llm, draft, places = graph_dependencies
    draft.days[0].candidates.append(Candidate(name='조회불가명소', category='SPOT', stay_minutes=60))

    def search(candidate, destination):
        if candidate.name == '조회불가명소':
            raise MapsProviderError(kind, status)
        return places[candidate.name]

    provider.search.side_effect = search
    result = await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0})
    stops = result['course'].itinerary.days[0].stops
    assert len(stops) == 5
    assert {stop.place.placeId for stop in stops} == {place.place.placeId for place in places.values()}
    assert {stop.place.placeName for stop in stops if stop.cost} == {'점심식당', '저녁식당'}
    provider.route.assert_not_awaited()
    llm.assert_awaited_once()


@pytest.mark.asyncio
async def test_places_are_looked_up_concurrently(request_data, graph_dependencies):
    from app.agent.course_graph import build_course_graph

    provider, history, _, _, places = graph_dependencies
    in_flight = peak = 0

    async def lookup(candidate, destination):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(.01)
        in_flight -= 1
        return places[candidate.name]

    provider.search.side_effect = lookup
    await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0})
    assert 1 < peak <= 8


@pytest.mark.asyncio
async def test_history_persists_and_isolated_by_user_and_destination(tmp_path, request_data):
    from app.services.course_history import CourseHistory, history_key

    path = tmp_path / 'history.sqlite3'
    history = CourseHistory(path=path)
    key = history_key(request_data)
    assert str(request_data.userId) not in key
    assert await history.record_if_novel(key, {'places/a', 'places/b'})
    reopened = CourseHistory(path=path)
    assert not await reopened.record_if_novel(key, {'places/b', 'places/a'})
    assert await reopened.recent(key) == [{'places/a', 'places/b'}]
    other = request_data.model_copy(deep=True)
    from uuid import UUID
    other.userId = UUID('550e8400-e29b-41d4-a716-446655440099')
    assert await reopened.recent(history_key(other)) == []
    other = request_data.model_copy(deep=True)
    other.tripCondition.destinationCity = '부산'
    assert await reopened.recent(history_key(other)) == []


@pytest.mark.asyncio
async def test_concurrent_history_claim_accepts_only_one_duplicate(tmp_path):
    from app.services.course_history import CourseHistory

    history = CourseHistory(path=tmp_path / 'history.sqlite3')
    claims = await asyncio.gather(*[history.record_if_novel('same-user', {'places/a', 'places/b'}) for _ in range(4)])
    assert sum(claims) == 1


@pytest.mark.asyncio
async def test_generation_stream_closes_graph_iterator(request_data, graph_dependencies, mocker):
    """Closing the public generator must immediately close its nested graph stream."""
    from app.agent.course_graph import stream_course_generation

    provider, history, _, _, _ = graph_dependencies
    provider.__aenter__ = AsyncMock(return_value=provider)
    provider.__aexit__ = AsyncMock(return_value=False)
    closed = asyncio.Event()

    async def graph_events(*args, **kwargs):
        try:
            yield 'custom', {'step': 'GENERATING_ROUTE', 'message': '시작'}
            await asyncio.Event().wait()
        finally:
            closed.set()

    graph = mocker.Mock()
    graph.astream.side_effect = graph_events
    mocker.patch('app.agent.course_graph.VerifiedMapsProvider', return_value=provider)
    mocker.patch('app.agent.course_graph.CourseHistory', return_value=history)
    mocker.patch('app.agent.course_graph.build_course_graph', return_value=graph)
    stream = stream_course_generation(request_data)
    assert (await anext(stream))[0] == 'progress'
    await stream.aclose()
    assert closed.is_set()
    provider.__aexit__.assert_awaited_once()


@pytest.mark.asyncio
async def test_balanced_day_rejects_only_meals(request_data, graph_dependencies):
    from app.agent.course_graph import build_course_graph

    provider, history, _, draft, _ = graph_dependencies
    draft.days[0].candidates = [candidate for candidate in draft.days[0].candidates if candidate.meal != 'none']
    with pytest.raises(ValueError):
        await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0})


def preference_profile(**scores):
    """Create a low-preference baseline with explicitly chosen high-score evidence."""
    from app.schemas.taste_profile import (
        ActivityPreferenceSchema,
        FoodPreferenceSchema,
        PreferredLocationTypeSchema,
        TasteProfileSchema,
        TravelPurposeSchema,
    )

    payload = {
        key: dict.fromkeys(model.model_fields, 1)
        for key, model in {
            'travelPurpose': TravelPurposeSchema,
            'activityPreference': ActivityPreferenceSchema,
            'preferredLocationType': PreferredLocationTypeSchema,
            'foodPreference': FoodPreferenceSchema,
        }.items()
    }
    payload.update(travelPaceDensity='balanced', spendingTendency='moderate', companionType='friends')
    for path, value in scores.items():
        section, field = path.split('__')
        payload[section][field] = value
    return TasteProfileSchema.model_validate(payload)


@pytest.mark.asyncio
async def test_same_museum_passes_actual_preference_evidence_to_writer(request_data, graph_dependencies, mocker):
    from uuid import UUID

    from app.agent.course_graph import build_course_graph

    provider, history, llm, _, places = graph_dependencies
    places['미술관'].place.category = 'CULTURE'
    from app.services.course_place_copy import _sources

    captured = []

    async def capture(request, course, **kwargs):
        captured.append(_sources(request, course))
        return course

    mocker.patch('app.agent.course_nodes.write_place_copy', side_effect=capture)
    request_data.tasteProfile = preference_profile(travelPurpose__culturalExperience=5)
    first = await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0})
    request_data.userId = UUID('550e8400-e29b-41d4-a716-446655440099')
    request_data.tasteProfile = preference_profile(activityPreference__viewing=5)
    second = await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0})
    assert first['course'].itinerary.days[0].stops[0].reason == ''
    assert second['course'].itinerary.days[0].stops[0].reason == ''
    assert captured[0][0][0]['compatible_preferences'][0]['label'] == '문화 체험'
    assert captured[1][0][0]['compatible_preferences'][0]['label'] == '관람'
    assert llm.await_count == 2  # Candidate generation remains independently bounded.


@pytest.mark.asyncio
@pytest.mark.parametrize('low_score', [1, 2, 3])
async def test_low_preference_scores_do_not_become_positive_reasons(request_data, graph_dependencies, low_score):
    from app.agent.course_graph import build_course_graph

    provider, history, _, _, places = graph_dependencies
    places['미술관'].place.category = 'CULTURE'
    request_data.tasteProfile = preference_profile(travelPurpose__culturalExperience=low_score)
    result = await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0})
    reason = result['course'].itinerary.days[0].stops[0].reason
    assert not any(claim in reason for claim in ['선호', '취향', '좋아하', '관심이 많'])
    assert reason == ''


@pytest.mark.asyncio
async def test_course_discards_untrusted_prose_from_candidate_draft(request_data, graph_dependencies):
    from app.agent.course_graph import build_course_graph

    provider, history, _, draft, places = graph_dependencies
    request_data.tasteProfile = preference_profile(travelPurpose__culturalExperience=5, preferredLocationType__beachResort=5, foodPreference__dietaryRestriction=5)
    places['미술관'].place.category = 'CULTURE'
    draft.days[0].candidates[0].category = 'CULTURE'
    unsafe = '숨은 명소이며 알레르기 안전을 보장하는 유명한 사진 명소'
    discard_legacy_draft_copy(draft, unsafe)
    result = await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0})
    course = result['course']
    assert course.itinerary.days[0].stops[0].place.category == 'CULTURE'
    for text in [stop.reason for stop in course.itinerary.days[0].stops]:
        assert unsafe not in text
        assert not any(claim in text for claim in ['알레르기', '숨은 명소', '사진 명소', '해변'])


@pytest.mark.asyncio
async def test_course_preserves_stay_duration_without_fabricating_arrival_times(request_data, graph_dependencies):
    from app.agent.course_graph import build_course_graph

    provider, history, _, draft, places = graph_dependencies
    request_data.tasteProfile = preference_profile(travelPurpose__culturalExperience=4)
    original = places['미술관'].place
    original.category = 'CULTURE'
    draft.days[0].candidates[0].stay_minutes = 75
    result = await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0})
    stop = result['course'].itinerary.days[0].stops[0]
    assert stop.stayMinutes == 75
    assert getattr(stop, 'arrivalTime', None) is None
    assert stop.reason == stop.memo == ''
    assert not any(fact in stop.reason for fact in ['10:00', '75분', '09:00', '60분'])


@pytest.mark.asyncio
async def test_place_reasons_only_use_selected_verified_places(request_data, graph_dependencies):
    from app.agent.course_graph import build_course_graph
    from app.agent.course_state import Candidate

    provider, history, _, draft, places = graph_dependencies
    request_data.tasteProfile = preference_profile(travelPurpose__culturalExperience=5, activityPreference__nightlife=5)
    places['미술관'].place.category = 'CULTURE'
    draft.days[0].candidates.append(Candidate(name='탈락한 나이트클럽', category='NIGHTLIFE', reason='밤문화 선호를 위한 장소'))
    provider.search.side_effect = lambda candidate, destination: places.get(candidate.name)
    discard_legacy_draft_copy(draft, '탈락한 나이트클럽에서 밤문화를 즐기는 코스')
    result = await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0})
    reasons = [stop.reason for stop in result['course'].itinerary.days[0].stops]
    assert all('탈락한' not in reason and '밤문화' not in reason for reason in reasons)
    assert all(reason == '' for reason in reasons)


@pytest.mark.asyncio
async def test_mbti_only_request_has_no_fabricated_fallback_copy(request_data, graph_dependencies):
    from app.agent.course_graph import build_course_graph

    provider, history, _, draft, _ = graph_dependencies
    discard_legacy_draft_copy(draft, 'ENFP이므로 외향적이고 모험적인 사용자')
    result = await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0})
    course = result['course']
    for stop in course.itinerary.days[0].stops:
        assert stop.reason == stop.memo == ''
        assert not any(claim in stop.reason for claim in ['외향', '모험', '선호', 'ENFP'])
    assert all('외향' not in stop.reason for stop in course.itinerary.days[0].stops)


@pytest.mark.asyncio
async def test_same_type_visits_remain_empty_until_copy_writer_succeeds(request_data, graph_dependencies):
    from app.agent.course_graph import build_course_graph

    provider, history, _, _, places = graph_dependencies
    request_data.tasteProfile = preference_profile(travelPurpose__culturalExperience=5)
    places['미술관'].place.category = places['공원'].place.category = 'CULTURE'
    course = (await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0}))['course']
    cultural_stops = [stop for stop in course.itinerary.days[0].stops if stop.place.category == 'CULTURE']
    assert len(cultural_stops) == 2
    assert all(stop.reason == stop.memo == '' for stop in cultural_stops)


@pytest.mark.asyncio
async def test_unverifiable_high_preferences_do_not_invent_venue_properties(request_data, graph_dependencies):
    from app.agent.course_graph import build_course_graph

    provider, history, _, _, places = graph_dependencies
    places['미술관'].place.category = 'CULTURE'
    places['공원'].place.category = 'NATURE'
    request_data.tasteProfile = preference_profile(
        activityPreference__photographyVideo=5,
        preferredLocationType__hiddenSpotPreferred=5,
        preferredLocationType__famousSpotPreferred=5,
        foodPreference__dietaryRestriction=5,
        foodPreference__localFoodActive=5,
    )
    result = await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0})
    texts = [stop.reason for stop in result['course'].itinerary.days[0].stops]
    for text in texts:
        assert not any(claim in text for claim in ['선호', '알레르기', '숨은', '유명', '사진', '현지 음식'])


@pytest.mark.asyncio
async def test_complete_waits_for_graph_natural_exhaustion_and_cleanup(request_data, graph_dependencies, mocker):
    """Consumers may close on complete, so LangGraph must already have ended normally."""
    from app.agent.course_graph import build_course_graph, stream_course_generation

    provider, history, _, _, _ = graph_dependencies
    course = (await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0}))['course']
    provider.__aenter__ = AsyncMock(return_value=provider)
    provider.__aexit__ = AsyncMock(return_value=False)
    exhausted = asyncio.Event()
    cleaned = asyncio.Event()
    cancelled = asyncio.Event()

    async def graph_events(*args, **kwargs):
        try:
            yield 'custom', {'step': 'GENERATING_ROUTE', 'message': '최종 검증 중'}
            yield 'updates', {'finalize': {'course': course.model_copy(deep=True)}}
            yield 'updates', {'finalize_course': {'course': course}}
            await asyncio.sleep(0)
            exhausted.set()
        except (asyncio.CancelledError, GeneratorExit):
            cancelled.set()
            raise
        finally:
            await asyncio.sleep(0)
            cleaned.set()

    graph = mocker.Mock()
    graph.astream.side_effect = graph_events
    mocker.patch('app.agent.course_graph.VerifiedMapsProvider', return_value=provider)
    mocker.patch('app.agent.course_graph.CourseHistory', return_value=history)
    mocker.patch('app.agent.course_graph.build_course_graph', return_value=graph)
    stream = stream_course_generation(request_data)
    try:
        assert (await anext(stream))[0] == 'progress'
        event, payload = await anext(stream)
        assert event == 'complete'
        assert payload['course'] == course.model_dump(by_alias=True, context={'public_response': True})
        assert exhausted.is_set()
        assert cleaned.is_set()
        provider.__aexit__.assert_awaited_once()
    finally:
        await stream.aclose()
    assert not cancelled.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize('terminal_failure', ['error', 'timeout'])
async def test_graph_failure_after_image_update_does_not_emit_complete(request_data, graph_dependencies, mocker, terminal_failure):
    """An image-enriched update alone is not proof that the graph run finished successfully."""
    from app.agent.course_graph import build_course_graph, stream_course_generation

    provider, history, _, _, _ = graph_dependencies
    course = (await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0}))['course']
    provider.__aenter__ = AsyncMock(return_value=provider)
    provider.__aexit__ = AsyncMock(return_value=False)

    async def graph_events(*args, **kwargs):
        yield 'custom', {'step': 'GENERATING_ROUTE', 'message': '검증 중'}
        yield 'updates', {'finalize': {'course': course}}
        yield 'updates', {'finalize_course': {'course': course}}
        if terminal_failure == 'timeout':
            await asyncio.Event().wait()
        raise RuntimeError('Graph failed before reaching normal termination')

    graph = mocker.Mock()
    graph.astream.side_effect = graph_events
    mocker.patch('app.agent.course_graph.VerifiedMapsProvider', return_value=provider)
    mocker.patch('app.agent.course_graph.CourseHistory', return_value=history)
    mocker.patch('app.agent.course_graph.build_course_graph', return_value=graph)
    events = []
    mocker.patch('app.core.config.settings.COURSE_TIMEOUT_SECONDS', .03)
    expected = TimeoutError if terminal_failure == 'timeout' else RuntimeError
    with pytest.raises(expected):
        async for event in stream_course_generation(request_data):
            events.append(event)
    assert [event[0] for event in events] == ['progress']


@pytest.mark.asyncio
async def test_actual_graph_root_callback_finishes_before_complete(request_data, graph_dependencies, mocker):
    """Observe real LangGraph root completion locally without sending tracing data."""
    from langchain_core.callbacks import AsyncCallbackHandler

    from app.agent.course_graph import build_course_graph, stream_course_generation

    normal_roots = []
    error_roots = []

    class RootTerminationObserver(AsyncCallbackHandler):
        async def on_chain_end(self, outputs, *, run_id, parent_run_id=None, **kwargs):
            if parent_run_id is None:
                normal_roots.append(run_id)

        async def on_chain_error(self, error, *, run_id, parent_run_id=None, **kwargs):
            if parent_run_id is None:
                error_roots.append(error)

    provider, history, _, _, _ = graph_dependencies
    provider.__aenter__ = AsyncMock(return_value=provider)
    provider.__aexit__ = AsyncMock(return_value=False)
    graph = build_course_graph(provider, history).with_config({'callbacks': [RootTerminationObserver()]})
    mocker.patch('app.agent.course_graph.VerifiedMapsProvider', return_value=provider)
    mocker.patch('app.agent.course_graph.CourseHistory', return_value=history)
    mocker.patch('app.agent.course_graph.build_course_graph', return_value=graph)
    stream = stream_course_generation(request_data)
    completed = False
    try:
        async for event, _ in stream:
            if event == 'complete':
                assert len(normal_roots) == 1
                assert error_roots == []
                completed = True
                break
    finally:
        await stream.aclose()
    assert completed
    assert len(normal_roots) == 1
    assert error_roots == []


@pytest.mark.asyncio
async def test_successful_graph_followed_by_cleanup_cancellation_closes_actual_http_stream(
    request_data, graph_dependencies, mocker,
):
    """A successful LangGraph trace cannot leave HTTP open if later cleanup is cancelled."""
    from httpx import ASGITransport, AsyncClient
    from langchain_core.callbacks import AsyncCallbackHandler

    from app.agent.course_graph import build_course_graph
    from app.core.config import settings
    from app.main import app

    ended = asyncio.Event()

    class Observer(AsyncCallbackHandler):
        async def on_chain_end(self, outputs, *, run_id, parent_run_id=None, **kwargs):
            if parent_run_id is None:
                ended.set()

    async def cancelled_cleanup(*args):
        assert ended.is_set()
        asyncio.current_task().cancel()
        await asyncio.sleep(0)

    provider, history, _, _, _ = graph_dependencies
    provider.__aenter__ = AsyncMock(return_value=provider)
    provider.__aexit__ = AsyncMock(side_effect=cancelled_cleanup)
    graph = build_course_graph(provider, history).with_config({'callbacks': [Observer()]})
    mocker.patch('app.agent.course_graph.VerifiedMapsProvider', return_value=provider)
    mocker.patch('app.agent.course_graph.CourseHistory', return_value=history)
    mocker.patch('app.services.course_service.CourseHistory', return_value=history)
    mocker.patch('app.agent.course_graph.build_course_graph', return_value=graph)
    mocker.patch.object(settings, 'INTERNAL_API_KEY', 'offline-api-key')
    mocker.patch.object(settings, 'GOOGLE_MAPS_API_KEY', 'offline-maps-key')

    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
        response = await asyncio.wait_for(client.post(
            '/internal/ai/courses', json=request_data.model_dump(mode='json'),
            headers={'X-Internal-Api-Key': 'offline-api-key'},
        ), timeout=2)
    assert response.status_code == 200 and ended.is_set()
    assert 'event: progress' in response.text
    assert '여행 코스를 완성하지 못했습니다.' in response.text
    assert 'event: complete' not in response.text
    assert 'CancelledError' not in response.text
    provider.__aexit__.assert_awaited_once()


@pytest.mark.asyncio
async def test_transient_place_failure_is_retried_without_negative_cache(request_data, graph_dependencies):
    from collections import Counter

    from app.agent.course_graph import build_course_graph
    from app.agent.course_state import DraftDay
    from app.agent.tools.verified_maps import MapsProviderError

    provider, history, llm, draft, places = graph_dependencies
    alternative = draft.days[0].candidates[1].model_copy(update={'name': '다른 점심식당'})
    refill = draft.model_copy(update={'days': [DraftDay(candidates=[alternative])]})
    llm.side_effect = [draft, refill]
    queries = Counter()

    async def search(candidate, destination):
        queries[candidate.name] += 1
        if candidate.name == '점심식당' and queries[candidate.name] == 1:
            raise MapsProviderError(kind='transient', status_code=503)
        if candidate.name == alternative.name:
            raise ValueError('No matching alternative')
        return places[candidate.name]

    provider.search.side_effect = search
    course = (await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0}))['course']
    assert len(course.itinerary.days[0].stops) == 5
    assert queries['점심식당'] == 2
    assert queries[alternative.name] == 1
    assert queries['미술관'] == queries['공원'] == queries['저녁식당'] == 1
    assert llm.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize('regional', [True, False])
async def test_area_plan_scopes_same_name_lookups_and_survives_date_repair(request_data, mocker, tmp_path, regional):
    """Distinct cities or neighborhoods keep separate Maps results during repairs."""
    import json
    from collections import Counter

    import httpx

    from app.agent.course_area_plan import DayAreaPlan
    from app.agent.course_graph import build_course_graph
    from app.agent.course_state import Candidate, CourseDraft, DraftDay
    from app.agent.tools.verified_maps import VerifiedMapsProvider
    from app.services.course_history import CourseHistory

    trip = request_data.tripCondition
    trip.destinationCountry = '미국'
    trip.destinationCity = '인디애나' if regional else '인디애나폴리스'
    trip.totalDays = 2
    plan = (
        DayAreaPlan(base_city='인디애나폴리스', neighborhood='다운타운'),
        DayAreaPlan(base_city='라피엣', neighborhood='다운타운') if regional
        else DayAreaPlan(base_city='인디애나폴리스', neighborhood='브로드리플'),
    )
    planner = mocker.patch('app.agent.course_nodes.plan_course_areas', return_value=plan)
    attempted_dates = []

    def day(index, *, needs_lunch=False):
        candidates = [
            Candidate(name='시립미술관', category='CULTURE'),
            Candidate(name=f'공원 {index}', category='NATURE'),
            Candidate(name=f'역사관 {index}', category='CULTURE'),
            Candidate(name=f'저녁식당 {index}', category='FOOD', meal='dinner'),
        ]
        if not needs_lunch:
            candidates.append(Candidate(name=f'점심식당 {index}', category='FOOD', meal='lunch'))
        return DraftDay(candidates=candidates)

    async def draft(request, *, feedback, area_plan, pending_days, existing_days, **kwargs):
        assert planner.await_count == 1
        assert area_plan == plan
        attempted_dates.append(tuple(pending_days))
        if pending_days == [0, 1]:
            days = [day(0), day(1, needs_lunch=True)]
        else:
            assert pending_days == [1] and set(existing_days) == {0}
            lunch = Candidate(name='점심식당 1', category='FOOD', meal='lunch')
            days = [existing_days[0], DraftDay(candidates=[lunch])]
        return CourseDraft(title='인디애나 여행', days=days)

    mocker.patch('app.agent.course_nodes.draft_candidates', side_effect=draft)
    mocker.patch('app.agent.course_nodes.write_place_copy', side_effect=lambda request, course, **_: course)
    observed = Counter()
    ids = {}

    def search(outgoing):
        assert outgoing.url.path == '/v1/places:searchText'
        assert outgoing.headers['X-Goog-FieldMask'] == 'places.id'
        name, neighborhood, city, *rest = json.loads(outgoing.content)['textQuery'].split(', ')
        assert rest == (['인디애나', '미국'] if regional else ['미국'])
        assert (city, neighborhood) in {(day.base_city, day.neighborhood) for day in plan}
        key = (name, city, neighborhood)
        observed[key] += 1
        identifier = ids.setdefault(key, f'venue-{len(ids)}')
        return httpx.Response(200, json={'places': [{'id': identifier}]})

    history = CourseHistory(path=tmp_path / 'history.sqlite3')
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(search)) as client,
        VerifiedMapsProvider(client=client, api_key='offline', language='ko') as provider,
    ):
        state = await build_course_graph(provider, history).ainvoke({'request': request_data})

    planner.assert_awaited_once()
    assert attempted_dates == [(0, 1), (1,)]
    assert state['area_plan'] == plan
    assert state['course'].destinationCity == trip.destinationCity
    assert len(observed) == 10 and set(observed.values()) == {1}
    for assigned, current in zip(plan, state['course'].itinerary.days, strict=True):
        assert len(current.stops) == 5
        museums = [stop.place for stop in current.stops if stop.place.placeName == '시립미술관']
        assert len(museums) == 1
        assert museums[0].placeId == ids[('시립미술관', assigned.base_city, assigned.neighborhood)]


@pytest.mark.asyncio
async def test_supplement_can_correct_the_category_of_a_rejected_name(request_data, graph_dependencies):
    from app.agent.course_graph import build_course_graph
    from app.agent.course_state import CourseDraft, DraftDay

    provider, history, llm, draft, places = graph_dependencies
    lunch = draft.days[0].candidates[1]
    raw = draft.model_dump()
    raw['days'][0]['candidates'][1]['category'] = 'CAFE'
    llm.side_effect = [
        CourseDraft.model_validate(raw), draft.model_copy(update={'days': [DraftDay(candidates=[lunch])]}),
    ]
    result = await build_course_graph(provider, history).ainvoke({'request': request_data})
    stops = result['course'].itinerary.days[0].stops
    assert {stop.place.placeId for stop in stops} == {place.place.placeId for place in places.values()}
    assert llm.await_count == 2
    assert '점심 식당 1곳 부족' in llm.await_args.kwargs['day_feedback'][0]
    assert [call.args[0] for call in provider.search.await_args_list if call.args[0].name == lunch.name] == [lunch]


@pytest.mark.asyncio
async def test_slow_optional_text_search_keeps_completed_lookup_results(request_data, graph_dependencies, mocker):
    from app.agent.course_graph import build_course_graph
    from app.agent.course_state import Candidate

    provider, history, llm, draft, places = graph_dependencies
    draft.days[0].candidates.append(Candidate(name='늦은 추가 후보', category='SPOT'))
    stopped = asyncio.Event()

    async def search(candidate, destination):
        if candidate.name == '늦은 추가 후보':
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()
        return places[candidate.name]

    mocker.patch('app.agent.course_nodes.FINALIZATION_RESERVE_SECONDS', 0.25)
    provider.search.side_effect = search
    async with asyncio.timeout(0.8) as timeout:
        result = await build_course_graph(provider, history).ainvoke({
            'request': request_data, 'deadline': timeout.when(),
        })
    assert stopped.is_set()
    assert len(result['course'].itinerary.days[0].stops) == 5
    llm.assert_awaited_once()


@pytest.mark.asyncio
async def test_temporary_llm_error_retries_inside_existing_attempt_budget(request_data, graph_dependencies):
    from app.agent.course_graph import build_course_graph

    provider, history, llm, draft, _ = graph_dependencies
    llm.side_effect = [TimeoutError('temporary model timeout'), draft]
    course = (await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0}))['course']
    assert len(course.itinerary.days[0].stops) == 5
    assert llm.await_count == 2


@pytest.mark.asyncio
async def test_history_write_failure_keeps_valid_course_and_logs_sanitized_notice(request_data, graph_dependencies, mocker, caplog):
    import sqlite3

    from app.agent.course_graph import build_course_graph

    provider, history, _, _, _ = graph_dependencies
    mocker.patch.object(history, 'record_if_novel', side_effect=sqlite3.OperationalError('database is locked'))
    course = (await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0}))['course']
    assert len(course.itinerary.days[0].stops) == 5
    assert all(stop.reason == stop.memo == '' for stop in course.itinerary.days[0].stops)
    assert 'Course history write unavailable' in caplog.text
    assert 'database is locked' not in caplog.text


@pytest.mark.asyncio
async def test_schema_parse_failure_is_repaired_without_unbounded_llm(request_data, graph_dependencies):
    from langchain_core.exceptions import OutputParserException

    from app.agent.course_graph import build_course_graph

    provider, history, llm, draft, _ = graph_dependencies
    llm.side_effect = [OutputParserException('malformed course'), draft]
    assert (await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0}))['course']
    assert llm.await_count == 2


@pytest.mark.asyncio
async def test_cancelled_llm_propagates_without_retry_or_history(request_data, graph_dependencies):
    from app.agent.course_graph import build_course_graph
    from app.services.course_history import history_key

    provider, history, llm, _, _ = graph_dependencies
    started = asyncio.Event()
    cleaned = asyncio.Event()

    async def blocking_draft(*args, **kwargs):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.set()

    llm.side_effect = blocking_draft
    task = asyncio.create_task(build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0}))
    try:
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert cleaned.is_set()
    llm.assert_awaited_once()
    assert await history.recent(history_key(request_data)) == []


@pytest.mark.asyncio
async def test_verified_course_serializes_under_current_api_and_passes_output_validator(request_data, graph_dependencies, mocker):
    from app.agent.course_graph import build_course_graph
    from scripts.verify_course_output import validate_output

    provider, history, _, _, _ = graph_dependencies

    async def approved_copy(request, course, **kwargs):
        for day in course.itinerary.days:
            for stop in day.stops:
                stop.reason = f'{stop.place.placeName}의 검토된 방문 경험'
                stop.memo = f'{stop.place.placeName}의 검토된 방문 행동'
        return course

    mocker.patch('app.agent.course_nodes.write_place_copy', side_effect=approved_copy)
    course = (await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0}))['course']
    output = {'completed': True, 'events': [{'event': 'progress', 'data': {'step': 'GENERATING_ROUTE', 'message': '검증 중'}}, {'event': 'complete', 'data': {}}], 'course': course.model_dump(by_alias=True, context={'public_response': True})}
    report = validate_output(request_data.model_dump(), output)
    assert report['passed'], report['errors']


@pytest.mark.asyncio
async def test_history_read_failure_keeps_valid_course_with_sanitized_diagnostics(request_data, graph_dependencies, mocker, caplog):
    from app.agent.course_graph import build_course_graph

    provider, history, _, _, _ = graph_dependencies
    mocker.patch.object(history, 'recent_profiles', side_effect=PermissionError('private path unavailable'))
    course = (await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0}))['course']
    assert len(course.itinerary.days[0].stops) == 5
    assert all(stop.reason == stop.memo == '' for stop in course.itinerary.days[0].stops)
    assert 'private path' not in course.model_dump_json()
    assert 'Course history read unavailable' in caplog.text
    assert 'private path' not in caplog.text


@pytest.mark.asyncio
async def test_model_authentication_failure_is_not_retried(request_data, graph_dependencies):
    import httpx
    from openai import APIStatusError

    from app.agent.course_graph import build_course_graph

    provider, history, llm, _, _ = graph_dependencies
    llm.side_effect = APIStatusError('permission denied', response=httpx.Response(403, request=httpx.Request('POST', 'https://gateway.abto.app/v1/chat/completions')), body=None)
    with pytest.raises(APIStatusError):
        await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0})
    llm.assert_awaited_once()
    provider.search.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_named_dinner_uses_verified_llm_named_replacement(request_data, graph_dependencies):
    from app.agent.course_graph import build_course_graph
    from app.agent.course_state import Candidate
    from app.agent.tools.verified_maps import VerifiedPlace

    provider, history, llm, draft, places = graph_dependencies
    named = Candidate(name='대안 식당', category='FOOD', meal='dinner', stay_minutes=45, cost=17500)
    places[named.name] = VerifiedPlace(places['저녁식당'].place.model_copy(update={'placeId': 'places/named-restaurant', 'placeName': named.name}))
    repaired = draft.model_copy(deep=True)
    repaired.days[0].candidates = [named if candidate.meal == 'dinner' else candidate for candidate in repaired.days[0].candidates]
    llm.side_effect = [draft, repaired]

    async def search(candidate, destination):
        if candidate.name == '저녁식당':
            raise ValueError('No verifiable venue for the initial named proposal')
        return places[candidate.name]

    provider.search.side_effect = search
    stops = (await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0}))['course'].itinerary.days[0].stops
    assert len(stops) == 5
    assert {stop.place.placeName for stop in stops} >= {'점심식당', '미술관', '공원', named.name}
    assert '저녁식당' not in {stop.place.placeName for stop in stops}
    stop = next(stop for stop in stops if stop.place.placeName == named.name)
    assert stop.stayMinutes == 45 and stop.cost == 17500
    assert stop.memo == stop.reason == ''
    assert llm.await_count == 2
    assert sum(call.args[0].name == named.name for call in provider.search.await_args_list) == 1
    assert all(call.args[0].name in places for call in provider.search.await_args_list)


@pytest.mark.asyncio
async def test_missing_named_meal_recovery_is_bounded_without_inventing_a_venue(request_data, graph_dependencies):
    from app.agent.course_graph import build_course_graph

    provider, history, llm, draft, _ = graph_dependencies
    draft.days[0].candidates = [candidate for candidate in draft.days[0].candidates if candidate.meal != 'dinner']
    with pytest.raises(ValueError):
        await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0})
    assert llm.await_count == 3
    first, feedback = [call.kwargs['day_feedback'][0] for call in llm.await_args_list[1:]]
    assert '후보 3곳' in first and '후보 4곳' in feedback
    assert '저녁 식당 1곳 부족' in feedback and '점심 식당' not in feedback


@pytest.mark.asyncio
async def test_failed_meal_lookup_uses_same_day_spare_before_refill(request_data, graph_dependencies):
    from app.agent.course_graph import build_course_graph
    from app.agent.tools.verified_maps import MapsProviderError, VerifiedPlace

    provider, history, llm, draft, places = graph_dependencies
    lunch = next(c for c in draft.days[0].candidates if c.meal == 'lunch')
    spare = lunch.model_copy(update={'name': '예비 식당'})
    draft.days[0].candidates.append(spare)
    places[spare.name] = VerifiedPlace(places[lunch.name].place.model_copy(
        update={'placeName': spare.name, 'placeId': 'places/spare'}
    ))

    async def search(candidate, destination):
        if candidate.name == lunch.name:
            raise MapsProviderError('not_found')
        return places[candidate.name]

    provider.search.side_effect = search
    state = await build_course_graph(provider, history).ainvoke({'request': request_data})
    assert 'places/spare' in {stop.place.placeId for stop in state['course'].itinerary.days[0].stops}
    llm.assert_awaited_once()


@pytest.mark.asyncio
async def test_meal_refills_bundle_both_roles_without_hidden_network_retries(request_data, graph_dependencies, mocker):
    from app.agent import course_drafting
    from app.agent.course_graph import build_course_graph
    from app.agent.course_state import CourseGenerationError

    provider, history, _, draft, _ = graph_dependencies
    mocker.patch('app.agent.course_nodes.draft_candidates', new=course_drafting.draft_candidates)
    draft.days[0].candidates = [c for c in draft.days[0].candidates if c.meal == 'none']
    daily = mocker.patch('app.agent.course_drafting._draft_day_candidates',
                         side_effect=[draft, TimeoutError(), TimeoutError(), TimeoutError(), TimeoutError()])
    with pytest.raises(CourseGenerationError):
        await build_course_graph(provider, history).ainvoke({'request': request_data})
    assert daily.await_count == 3
    feedback = daily.await_args.kwargs['feedback']
    assert '점심 식당 1곳 부족' in feedback and '저녁 식당 1곳 부족' in feedback
    assert '명소 1곳 부족' not in feedback


@pytest.mark.asyncio
@pytest.mark.parametrize('explicit_deadline', [False, True])
async def test_draft_phase_uses_shared_budget_without_forty_six_second_cap(request_data, graph_dependencies, explicit_deadline):
    from app.agent.course_graph import build_course_graph

    provider, history, llm, _, _ = graph_dependencies
    state = {'request': request_data, 'attempt': 0}
    if explicit_deadline:
        state['deadline'] = asyncio.get_running_loop().time() + 300
    await build_course_graph(provider, history).ainvoke(state)
    draft_deadline = llm.call_args.kwargs['deadline']
    if explicit_deadline:
        assert asyncio.get_running_loop().time() + 240 < draft_deadline <= state['deadline']
    else:
        assert draft_deadline is None


@pytest.mark.asyncio
async def test_stream_passes_outer_deadline_and_publishes_terminal_course_update(request_data, graph_dependencies, mocker):
    from app.agent.course_graph import build_course_graph, stream_course_generation

    provider, history, _, _, _ = graph_dependencies
    original = (await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0}))['course']
    enriched = original.model_copy(deep=True)
    enriched.totalCost = original.totalCost + 120000
    captured = []
    async def graph_events(state, **kwargs):
        captured.append(state)
        yield 'updates', {'finalize': {'course': original}}
        yield 'updates', {'finalize_course': {'course': enriched}}
    graph = mocker.Mock()
    graph.astream.side_effect = graph_events
    provider.__aenter__ = AsyncMock(return_value=provider)
    provider.__aexit__ = AsyncMock(return_value=False)
    mocker.patch('app.agent.course_graph.VerifiedMapsProvider', return_value=provider)
    mocker.patch('app.agent.course_graph.CourseHistory', return_value=history)
    mocker.patch('app.agent.course_graph.build_course_graph', return_value=graph)
    before = asyncio.get_running_loop().time()
    events = [event async for event in stream_course_generation(request_data)]
    assert len(events) == 1 and events[0][0] == 'complete'
    assert events[0][1]['course']['totalCost'] == enriched.totalCost
    from app.core.config import settings
    assert captured[0]['deadline'] - before == pytest.approx(settings.COURSE_TIMEOUT_SECONDS - 1, abs=.1)


@pytest.mark.asyncio
async def test_verified_place_prose_streams_progress_and_preserves_complete(request_data, graph_dependencies, mocker):
    from app.agent.course_graph import build_course_graph, stream_course_generation

    provider, history, llm, _, _ = graph_dependencies
    graph = build_course_graph(provider, history)
    provider.__aenter__ = AsyncMock(return_value=provider)
    provider.__aexit__ = AsyncMock(return_value=False)
    mocker.patch('app.agent.course_graph.VerifiedMapsProvider', return_value=provider)
    mocker.patch('app.agent.course_graph.CourseHistory', return_value=history)
    mocker.patch('app.agent.course_graph.build_course_graph', return_value=graph)
    events = [event async for event in stream_course_generation(request_data)]
    complete = [payload for event, payload in events if event == 'complete']
    assert len(complete) == 1 and events[-1][0] == 'complete'
    for message_part in ('추천 이유', '방문 팁'):
        assert any(event == 'progress' and message_part in payload['message'] for event, payload in events)
    assert all(payload['step'] == 'GENERATING_ROUTE' for event, payload in events if event == 'progress')
    stops = complete[0]['course']['itinerary']['days'][0]['stops']
    assert len(stops) == 5
    assert all('transportToNext' not in stop for stop in stops)
    assert all(stop['reason'] == stop['memo'] == '' for stop in stops)
    assert all(not any(claim in stop['memo'] for claim in ['영업시간 미확인', '영업시간 확인됨', '영업 중', '영업중']) for stop in stops)
    assert provider.search.await_count == 5
    provider.route.assert_not_awaited()
    llm.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize('remaining_seconds', [13, 19])
async def test_course_completes_without_optional_prose_near_deadline(request_data, graph_dependencies, remaining_seconds):
    from app.agent.course_graph import build_course_graph

    provider, history, llm, _, _ = graph_dependencies
    course = (await build_course_graph(provider, history).ainvoke({
        'request': request_data, 'attempt': 0,
        'deadline': asyncio.get_running_loop().time() + remaining_seconds,
    }))['course']
    assert len(course.itinerary.days[0].stops) == 5
    assert all(stop.reason == stop.memo == '' for stop in course.itinerary.days[0].stops)
    llm.assert_awaited_once()


@pytest.mark.asyncio
async def test_concurrent_history_duplicate_keeps_completed_course_and_final_copy(request_data, graph_dependencies, mocker):
    from app.agent.course_graph import build_course_graph

    provider, history, llm, _, _ = graph_dependencies
    claim = mocker.patch.object(history, 'record_if_novel', new_callable=AsyncMock, return_value=False)
    writer = mocker.patch('app.agent.course_nodes.write_place_copy', side_effect=lambda request, course, **kwargs: course)
    result = (await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0}))['course']
    claim.assert_awaited_once()
    llm.assert_awaited_once()
    writer.assert_awaited_once()
    assert all(stop.reason == stop.memo == '' for day in result.itinerary.days for stop in day.stops)


@pytest.mark.asyncio
async def test_default_graph_never_applies_unsubstantiated_model_place_facts(request_data, graph_dependencies):
    from app.agent.course_graph import build_course_graph

    provider, history, llm, draft, _ = graph_dependencies
    discard_legacy_draft_copy(draft, '아늑한 옥상 정원에서 왕실의 유물과 세계 최초의 전시를 만나보세요.')
    updates = [update async for update in build_course_graph(provider, history).astream({'request': request_data, 'attempt': 0}, stream_mode='updates')]
    baseline = next(update['finalize']['course'] for update in updates if 'finalize' in update)
    course = updates[-1]['finalize_course']['course']
    llm.assert_awaited_once()
    assert len(course.itinerary.days[0].stops) == 5
    for expected, stop in zip(baseline.itinerary.days[0].stops, course.itinerary.days[0].stops):
        assert stop.place == expected.place
        assert (stop.reason, stop.memo) == (expected.reason, expected.memo)
        assert stop.reason == stop.memo == ''
        assert not any(claim in stop.reason + stop.memo for claim in ('도심 전망', '아늑한', '왕실의 유물', '옥상 정원', '느티나무', '세계 최초', '셰프'))


@pytest.mark.asyncio
async def test_transient_named_meal_lookup_retries_without_losing_verified_attractions(request_data, graph_dependencies):
    from collections import Counter

    from app.agent.course_graph import build_course_graph
    from app.agent.tools.verified_maps import MapsProviderError

    provider, history, llm, _, places = graph_dependencies
    queries = Counter()

    async def search(candidate, destination):
        queries[candidate.name] += 1
        if candidate.name == '저녁식당' and queries[candidate.name] == 1:
            raise MapsProviderError('transient')
        return places[candidate.name]

    provider.search.side_effect = search
    course = (await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0}))['course']
    assert len(course.itinerary.days[0].stops) == 5
    assert {stop.place.placeId for stop in course.itinerary.days[0].stops} == {venue.place.placeId for venue in places.values()}
    assert queries['저녁식당'] == 2 and queries['미술관'] == queries['공원'] == queries['역사관'] == 1
    assert llm.await_count == 2


@pytest.mark.asyncio
async def test_optional_cost_logging_error_cannot_discard_completed_course(request_data, graph_dependencies, mocker):
    from app.agent.course_graph import build_course_graph, stream_course_generation
    from app.services.maps_cost import MapsCostMetrics

    provider, history, llm, _, _ = graph_dependencies
    provider.metrics = MapsCostMetrics()
    mocker.patch.object(provider.metrics, 'snapshot', side_effect=RuntimeError('private metrics detail'))
    graph = build_course_graph(provider, history)
    provider.__aenter__ = AsyncMock(return_value=provider)
    provider.__aexit__ = AsyncMock(return_value=False)
    mocker.patch('app.agent.course_graph.VerifiedMapsProvider', return_value=provider)
    mocker.patch('app.agent.course_graph.CourseHistory', return_value=history)
    mocker.patch('app.agent.course_graph.build_course_graph', return_value=graph)
    events = [event async for event in stream_course_generation(request_data)]
    complete = [payload for event, payload in events if event == 'complete']
    assert len(complete) == 1 and events[-1][0] == 'complete'
    stops = complete[0]['course']['itinerary']['days'][0]['stops']
    assert len(stops) == 5
    assert all(stop['reason'] == stop['memo'] == '' for stop in stops)
    assert all('transportToNext' not in stop for stop in stops)
    assert 'private' not in str(complete)
    llm.assert_awaited_once()


@pytest.mark.asyncio
async def test_history_uses_one_snapshot_and_damaged_rows_do_not_fail_generation(request_data, graph_dependencies, mocker):
    import sqlite3
    import time

    from app.agent.course_graph import build_course_graph
    from app.services.course_history import history_key

    provider, history, llm, _, _ = graph_dependencies
    await history.ensure_available()
    with sqlite3.connect(history.path) as db:
        db.execute('INSERT INTO courses VALUES (?, ?, ?, ?)', (history_key(request_data), 'damaged', '{broken-json', time.time()))
    read_profiles = mocker.spy(history, 'recent_profiles')
    read_ids = mocker.spy(history, 'recent')
    course = (await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0}))['course']
    assert len(course.itinerary.days[0].stops) == 5
    assert all(stop.reason == stop.memo == '' for stop in course.itinerary.days[0].stops)
    read_profiles.assert_awaited_once_with(history_key(request_data))
    read_ids.assert_not_awaited()
    llm.assert_awaited_once()
