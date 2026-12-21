"""Exercise compact output, required travel costs and deduplicated lookups."""

from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from app.agent.course_graph import build_course_graph, stream_course_generation
from app.agent.course_state import (
    Candidate,
    DayTravelEstimate,
    DraftDay,
    TransportEstimate,
)
from app.agent.tools.verified_maps import (
    InternalPlaceSchema,
    VerifiedPlace,
)
from app.services.course_localization import progress_message
from tests.test_course_graph import graph_dependencies as _graph_dependencies
from tests.test_course_graph import request_data as _request_data

# Export only the shared fixture objects into this module, without collecting its tests.
graph_dependencies = _graph_dependencies
request_data = _request_data


def use_overseas_destination(request, provider):
    """Use a Japanese destination for itinerary and Maps tests."""
    request.tripCondition.destinationCountry = '일본'
    request.tripCondition.destinationCity = '도쿄'
    provider.resolve_destination.return_value = replace(
        provider.resolve_destination.return_value,
        country_name='일본', city_name='Tokyo',
    )


def add_second_day(request, draft, places):
    """Reuse normal fixtures with distinct verified identities on the next date."""
    request.tripCondition.totalDays = 2
    candidates = []
    for candidate in draft.days[0].candidates[:5]:
        other = candidate.model_copy(update={'name': candidate.name + '-2일차'})
        original = places[candidate.name]
        places[other.name] = VerifiedPlace(
            original.place.model_copy(update={'placeId': original.place.placeId + '-day2', 'placeName': other.name}),
        )
        candidates.append(other)
    draft.days.append(DraftDay(candidates=candidates))


def add_deferred_places(draft, places):
    """Fill the first day with distinct alternatives for failed ID matches."""
    for candidate in draft.days[0].candidates:
        if candidate.meal == 'none':
            candidate.stay_minutes = 30
    for index in range(4):
        candidate = Candidate(name=f'추가명소{index + 1}', category='CULTURE', stay_minutes=30)
        draft.days[0].candidates.append(candidate)
        places[candidate.name] = VerifiedPlace(InternalPlaceSchema(
            placeId=f'places/extra-{index}', placeName=candidate.name, category='CULTURE',
        ))


@pytest.mark.asyncio
async def test_real_graph_includes_travel_estimates_and_keeps_over_budget_course(
    request_data, graph_dependencies,
):
    provider, history, llm, draft, places = graph_dependencies
    use_overseas_destination(request_data, provider)
    add_second_day(request_data, draft, places)
    request_data.tripCondition.budget = 20000
    draft.days[0].travel_estimate = DayTravelEstimate(
        arrival_transport=TransportEstimate(mode='air', cost_krw=128_000),
        lodging_cost=97_500,
    )
    draft.days[1].travel_estimate = DayTravelEstimate(
        departure_transport=TransportEstimate(mode='air', cost_krw=135_000),
    )
    graph = build_course_graph(provider, history)
    course = None
    progress = []
    async for mode, value in graph.astream(
        {'request': request_data, 'attempt': 0}, stream_mode=['custom', 'updates'],
    ):
        if mode == 'custom':
            progress.append(value)
        elif 'finalize_course' in value:
            course = value['finalize_course']['course']
    assert course is not None and course.totalCost == 430_500
    assert course.totalCost > request_data.tripCondition.budget
    assert len(course.itinerary.days) == 2
    assert all(len(day.stops) >= 5 for day in course.itinerary.days)
    ids = [stop.place.placeId for day in course.itinerary.days for stop in day.stops]
    assert len(ids) == len(set(ids))
    assert any('예산' in message['message'] for message in progress)
    assert any(item['message'] == progress_message('ko', 'quote_estimated', items=('transport', 'lodging'))
               for item in progress)
    llm.assert_awaited_once()


@pytest.mark.asyncio
async def test_nine_candidates_are_looked_up_at_most_once(
    request_data, graph_dependencies,
):
    provider, history, llm, draft, places = graph_dependencies
    add_deferred_places(draft, places)
    updates = [update async for update in build_course_graph(provider, history).astream(
        {'request': request_data, 'attempt': 0}, stream_mode='updates',
    )]
    course = updates[-1]['finalize_course']['course']
    assert 5 <= len(course.itinerary.days[0].stops) <= 6
    searched = {call.args[0].name for call in provider.search.await_args_list}
    assert provider.search.await_count == len(searched) <= len(draft.days[0].candidates)
    assert {stop.place.placeName for stop in course.itinerary.days[0].stops} <= searched
    llm.assert_awaited_once()


@pytest.mark.asyncio
async def test_travel_estimates_affect_the_budget_rank_of_verified_visits(
    request_data, graph_dependencies,
):
    """Subtract transport costs before comparing available lunch estimates."""
    provider, history, llm, draft, places = graph_dependencies
    use_overseas_destination(request_data, provider)
    request_data.tripCondition.budget = 140_000
    day = draft.days[0]
    day.travel_estimate = DayTravelEstimate(
        arrival_transport=TransportEstimate(mode='ground', cost_krw=57_000),
        departure_transport=TransportEstimate(mode='ground', cost_krw=53_000),
    )
    lunch = day.candidates[1]
    local_lunch = lunch.model_copy(update={'name': '현지 실속 점심', 'cost': 8_000})
    day.candidates.append(local_lunch)
    places[local_lunch.name] = VerifiedPlace(InternalPlaceSchema(
        placeId='local-lunch', placeName=local_lunch.name, category='FOOD',
    ))

    result = await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0})

    course = result['course']
    assert '도쿄' in llm.await_args.kwargs['feedback']
    assert '현지' in llm.await_args.kwargs['feedback']
    assert any(stop.place.placeId == 'local-lunch' for stop in course.itinerary.days[0].stops)
    assert course.totalCost == 138_000


@pytest.mark.asyncio
async def test_deferred_id_candidates_restore_failed_day_before_another_llm_call(request_data, graph_dependencies):
    provider, history, llm, draft, places = graph_dependencies
    add_second_day(request_data, draft, places)
    add_deferred_places(draft, places)
    missing = {'미술관', '공원'}

    async def search(candidate, destination):
        if candidate.name in missing:
            raise ValueError('No place ID matched the proposal')
        return places[candidate.name]

    provider.search.side_effect = search
    final = (await build_course_graph(provider, history).ainvoke({
        'request': request_data, 'attempt': 0,
    }))['course']
    assert all(len(day.stops) >= 5 for day in final.itinerary.days)
    assert not any(stop.place.placeName in missing for stop in final.itinerary.days[0].stops)
    assert any(stop.place.placeName.startswith('추가명소') for stop in final.itinerary.days[0].stops)
    ids = [stop.place.placeId for day in final.itinerary.days for stop in day.stops]
    assert len(ids) == len(set(ids))
    llm.assert_awaited_once()


@pytest.mark.asyncio
async def test_stream_publishes_model_generated_transport_costs(
    request_data, graph_dependencies, mocker,
):
    provider, history, llm, draft, _ = graph_dependencies
    use_overseas_destination(request_data, provider)
    draft.days[0].travel_estimate = DayTravelEstimate(
        arrival_transport=TransportEstimate(mode='air', cost_krw=114_321),
        departure_transport=TransportEstimate(mode='air', cost_krw=147_832),
    )
    provider.__aenter__ = AsyncMock(return_value=provider)
    provider.__aexit__ = AsyncMock(return_value=False)
    maps_factory = mocker.patch('app.agent.course_graph.VerifiedMapsProvider', return_value=provider)
    mocker.patch('app.agent.course_graph.CourseHistory', return_value=history)
    events = [event async for event in stream_course_generation(request_data)]
    complete = [payload for event, payload in events if event == 'complete']
    assert len(complete) == 1 and events[-1][0] == 'complete'
    assert complete[0]['course']['totalCost'] == 297_153
    assert len(complete[0]['course']['itinerary']['days'][0]['stops']) == 5
    assert maps_factory.call_args.kwargs['language'] == request_data.language
    assert any(event == 'progress' and payload['message'] == progress_message('ko', 'quote_estimated', items=('transport',))
               for event, payload in events)
    provider.__aexit__.assert_awaited_once()
    llm.assert_awaited_once()
