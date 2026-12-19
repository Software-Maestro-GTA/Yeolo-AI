"""Exercise real itinerary and anchor resolution against an ID-only Maps transport."""

import json
from collections import Counter
from unittest.mock import AsyncMock

import httpx
import pytest

from app.agent.course_graph import build_course_graph
from app.agent.course_state import (
    Candidate,
    CourseDraft,
    DayTravelEstimate,
    DraftDay,
    TransportEstimate,
)
from app.agent.tools.verified_maps import VerifiedMapsProvider
from app.schemas.course import CourseRequestSchema
from app.schemas.course_anchors import (
    AirportCandidate,
    AnchorCandidates,
    NamedLodgingCandidate,
)
from app.services.course_history import CourseHistory, history_key
from tests.test_course_api_contract import assert_complete_contract


@pytest.mark.asyncio
async def test_four_day_course_and_anchors_use_text_search_ids_only(mocker, tmp_path):
    """Place independently verified endpoints and overnight stops in one finalization."""
    request = CourseRequestSchema.model_validate({
        'userId': '550e8400-e29b-41d4-a716-446655440000', 'language': 'ko', 'mbti': 'INTJ',
        'tripCondition': {'destinationCountry': '일본', 'destinationCity': '도쿄',
                          'startDate': '2027-01-10', 'totalDays': 4, 'budget': 900000},
    })
    requests = Counter()
    ids_by_name = {}
    proposals = []
    for day_index in range(4):
        candidates = []
        for index, (category, meal) in enumerate([
            ('CULTURE', 'none'), ('FOOD', 'lunch'), ('NATURE', 'none'),
            ('FOOD', 'dinner'), ('CULTURE', 'none'),
        ]):
            name = f'장소 {day_index}-{index}'
            ids_by_name[name] = f'venue-{day_index}-{index}'
            candidates.append(Candidate(name=name, category=category, meal=meal,
                                        stay_minutes=30 if meal == 'none' else 45,
                                        cost=0 if meal == 'none' else 15000))
        proposals.append(DraftDay(candidates=candidates))
    arrival = AirportCandidate(name='하네다 공항', display_name='도쿄 하네다 국제공항', iata_code='HND')
    departure = AirportCandidate(name='나리타 공항', display_name='나리타 국제공항', iata_code='NRT')
    first_hotel = NamedLodgingCandidate(name='도쿄 호텔', display_name='도쿄 호텔 EAST')
    next_hotel = NamedLodgingCandidate(name='우에노 호텔')
    proposals[0].anchor_candidates = AnchorCandidates(arrival_airports=[arrival], lodgings=[first_hotel])
    proposals[1].anchor_candidates = AnchorCandidates(lodgings=[first_hotel])
    proposals[2].anchor_candidates = AnchorCandidates(lodgings=[next_hotel])
    proposals[3].anchor_candidates = AnchorCandidates(departure_airports=[departure])
    proposals[0].travel_estimate = DayTravelEstimate(
        arrival_transport=TransportEstimate(mode='air', cost_krw=171_500), lodging_cost=76_000,
    )
    proposals[1].travel_estimate = DayTravelEstimate(lodging_cost=84_500)
    proposals[2].travel_estimate = DayTravelEstimate(lodging_cost=102_000)
    proposals[3].travel_estimate = DayTravelEstimate(
        departure_transport=TransportEstimate(mode='air', cost_krw=213_500),
    )
    model = mocker.patch('app.agent.course_nodes.draft_candidates', new_callable=AsyncMock,
                         return_value=CourseDraft(title='도쿄 여행', days=proposals))
    mocker.patch('app.agent.course_nodes.write_place_copy', side_effect=lambda request, course, **kwargs: course)

    def transport(outgoing):
        assert outgoing.method == 'POST'
        assert str(outgoing.url) == 'https://places.googleapis.com/v1/places:searchText'
        assert outgoing.headers['X-Goog-FieldMask'] == 'places.id'
        query = json.loads(outgoing.content)['textQuery']
        requests[query] += 1
        if '하네다 공항' in query or 'HND airport' in query:
            identifier = 'airport-HND'
        elif '나리타 공항' in query or 'NRT airport' in query:
            identifier = 'airport-NRT'
        elif '도쿄 호텔' in query:
            identifier = 'hotel-Tokyo'
        elif '우에노 호텔' in query:
            identifier = 'hotel-Ueno'
        else:
            name, context = query.split(', ', 1)
            assert '도쿄' in context and '일본' in context
            identifier = ids_by_name[name]
        return httpx.Response(200, json={'places': [{'id': identifier}]})

    history = CourseHistory(path=tmp_path / 'history.sqlite3')
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client,
        VerifiedMapsProvider(client=client, api_key='offline', language='ko') as provider,
    ):
        state = await build_course_graph(provider, history).ainvoke({'request': request, 'attempt': 0})
        metrics = provider.metrics.snapshot()
    wire = state['course'].model_dump(by_alias=True, context={'public_response': True})
    assert_complete_contract({'course': wire})
    days = wire['itinerary']['days']
    assert [day['date'] for day in days] == [f'2027-01-{day}' for day in range(10, 14)]
    first, second, third, last = [day['stops'] for day in days]
    assert first[0]['place']['placeId'] == 'airport-HND'
    assert last[-1]['place']['placeId'] == 'airport-NRT'
    assert first[0]['place']['placeName'] == arrival.display_name
    assert last[-1]['place']['placeName'] == departure.display_name
    assert first[-1]['place']['placeName'] == second[-1]['place']['placeName'] == first_hotel.display_name
    assert third[-1]['place']['placeName'] == next_hotel.name
    assert [stops[-1]['place']['placeId'] for stops in (first, second, third)] == [
        'hotel-Tokyo', 'hotel-Tokyo', 'hotel-Ueno',
    ]
    assert all([stop['sequence'] for stop in day['stops']] == list(range(1, len(day['stops']) + 1)) for day in days)
    assert (first[0]['cost'], last[-1]['cost']) == (171_500, 213_500)
    assert [stops[-1]['cost'] for stops in (first, second, third)] == [76_000, 84_500, 102_000]
    assert wire['totalCost'] == 767_500
    assert wire['totalCost'] == sum(stop['cost'] for day in days for stop in day['stops'])
    ordinary = {stop['place']['placeId'] for stop in first[1:-1] + second[:-1] + third[:-1] + last[:-1]}
    assert ordinary == set(ids_by_name.values())
    recent, = await history.recent(history_key(request))
    assert {value.removeprefix('places/') for value in recent} == ordinary
    assert all(count == 1 for count in requests.values())
    assert set(metrics['skus']) == {'text_search_ids'}
    assert metrics['estimated_list_cost_usd'] == 0
    assert metrics['skus']['text_search_ids']['requests'] == requests.total() == 26
    model.assert_awaited_once()
