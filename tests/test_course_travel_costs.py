"""Verify planning costs through graph ordering, budget allocation, and serialization."""

from unittest.mock import AsyncMock

import pytest

from app.agent.course_graph import build_course_graph
from app.agent.course_state import DayTravelEstimate, TransportEstimate
from app.agent.tools.verified_maps import InternalPlaceSchema, VerifiedPlace
from app.schemas.course_anchors import AirportCandidate, AnchorCandidates
from app.services.course_localization import progress_message
from tests.test_course_api_contract import assert_complete_contract
from tests.test_course_contract_v2 import add_second_day, use_overseas_destination
from tests.test_course_graph import graph_dependencies as _graph_dependencies
from tests.test_course_graph import request_data as _request_data

graph_dependencies = _graph_dependencies
request_data = _request_data


@pytest.mark.asyncio
async def test_draft_estimates_are_counted_once_even_without_anchor_ids(
    request_data, graph_dependencies,
):
    provider, history, llm, draft, places = graph_dependencies
    use_overseas_destination(request_data, provider)
    add_second_day(request_data, draft, places)
    draft.days[0].travel_estimate = DayTravelEstimate(
        arrival_transport=TransportEstimate(mode='air', cost_krw=121_000),
        lodging_cost=94_500,
    )
    draft.days[1].travel_estimate = DayTravelEstimate(
        departure_transport=TransportEstimate(mode='air', cost_krw=143_200),
    )

    final = None
    progress = []
    stages = []
    graph = build_course_graph(provider, history)
    async for mode, update in graph.astream(
        {'request': request_data, 'attempt': 0}, stream_mode=['custom', 'updates'],
    ):
        if mode == 'custom':
            progress.append(update)
        else:
            stages.extend(update)
            if 'finalize_course' in update:
                final = update['finalize_course']['course']

    assert final is not None
    assert stages.index('prepare') < stages.index('plan_areas') < stages.index('draft')
    assert 'quote_trip' not in stages
    assert final.totalCost == 428_700
    assert all(len(day.stops) >= 5 for day in final.itinerary.days)
    assert sum(stop.cost for day in final.itinerary.days for stop in day.stops) == 70_000
    payload = {'course': final.model_dump(by_alias=True, context={'public_response': True})}
    assert_complete_contract(payload)
    assert any(item['message'] == progress_message('ko', 'quote_estimated', items=('transport', 'lodging'))
               for item in progress)
    llm.assert_awaited_once()


@pytest.mark.asyncio
async def test_mixed_modes_only_lookup_air_endpoint_and_disclose_missing_estimates(
    request_data, graph_dependencies,
):
    provider, history, llm, draft, places = graph_dependencies
    use_overseas_destination(request_data, provider)
    add_second_day(request_data, draft, places)
    airport = AirportCandidate(name='나리타 공항', iata_code='NRT')
    excluded = AirportCandidate(name='하네다 공항', iata_code='HND')
    draft.days[0].anchor_candidates = AnchorCandidates(arrival_airports=[excluded])
    draft.days[0].travel_estimate = DayTravelEstimate(
        arrival_transport=TransportEstimate(mode='ground', cost_krw=78_000),
    )
    draft.days[1].travel_estimate = DayTravelEstimate(
        departure_transport=TransportEstimate(mode='air'),
    )
    draft.days[1].anchor_candidates = AnchorCandidates(departure_airports=[airport])
    provider.search_airport_candidate = AsyncMock(return_value=VerifiedPlace(InternalPlaceSchema(
        placeId='narita-airport', placeName=airport.name, category='airport',
    )))

    final = None
    progress = []
    async for mode, value in build_course_graph(provider, history).astream(
        {'request': request_data, 'attempt': 0}, stream_mode=['custom', 'updates'],
    ):
        if mode == 'custom':
            progress.append(value['message'])
        elif 'finalize_course' in value:
            final = value['finalize_course']['course']

    assert final is not None and final.totalCost == 148_000
    first, last = final.itinerary.days
    assert not any(stop.place.category == 'airport' for stop in first.stops)
    assert last.stops[-1].place.placeId == 'narita-airport'
    assert last.stops[-1].cost == 0
    assert progress_message('ko', 'quote_missing', items=('transport', 'lodging')) in progress
    provider.search_airport_candidate.assert_awaited_once()
    assert provider.search_airport_candidate.await_args.args[0].iata_code == 'NRT'
    llm.assert_awaited_once()


@pytest.mark.asyncio
async def test_one_day_air_trip_reuses_airport_id_without_splitting_estimates(
    request_data, graph_dependencies,
):
    provider, history, llm, draft, _ = graph_dependencies
    use_overseas_destination(request_data, provider)
    airport = AirportCandidate(name='하네다 공항', iata_code='HND')
    draft.days[0].anchor_candidates = AnchorCandidates(arrival_airports=[airport], departure_airports=[airport])
    draft.days[0].travel_estimate = DayTravelEstimate(
        arrival_transport=TransportEstimate(mode='air', cost_krw=103_122),
        departure_transport=TransportEstimate(mode='air', cost_krw=147_419),
    )
    provider.search_airport_candidate = AsyncMock(return_value=VerifiedPlace(InternalPlaceSchema(
        placeId='hnd-airport', placeName=airport.name, category='airport',
    )))
    provider.search_lodging = AsyncMock(side_effect=AssertionError('Day trip must not look up lodging'))
    result = await build_course_graph(provider, history).ainvoke({'request': request_data, 'attempt': 0})

    course = result['course']
    assert course.totalCost == 285_541
    stops = course.itinerary.days[0].stops
    assert len(stops) == 7
    assert stops[0].place.placeId == stops[-1].place.placeId == 'hnd-airport'
    assert (stops[0].cost, stops[-1].cost) == (103_122, 147_419)
    assert sum(stop.cost for stop in stops) == course.totalCost
    provider.search_airport_candidate.assert_awaited_once()
    provider.search_lodging.assert_not_awaited()
    llm.assert_awaited_once()
