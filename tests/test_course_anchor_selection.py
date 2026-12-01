"""Exercise optional nightly stays and airport endpoints through the resolver."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from app.agent.tools.verified_maps import (
    Destination,
    InternalPlaceSchema,
    VerifiedPlace,
)
from app.schemas.course import CourseRequestSchema
from app.schemas.course_anchors import (
    AirportCandidate,
    AnchorCandidates,
    NamedLodgingCandidate,
)
from app.services.course_anchor_selection import (
    ResolvedCourseAnchors,
    resolve_course_anchors,
)

NARITA = AirportCandidate(name='成田国際空港', english_name='Narita Airport', iata_code='NRT')
HANEDA = AirportCandidate(name='羽田空港', english_name='Haneda Airport', iata_code='HND')
HOTEL_EAST = NamedLodgingCandidate(name='Tokyo East Hotel', display_name='도쿄 이스트 호텔')
HOTEL_WEST = NamedLodgingCandidate(name='Tokyo West Hotel', display_name='도쿄 웨스트 호텔')


def place(identifier: str, name: str, category: str) -> VerifiedPlace:
    return VerifiedPlace(InternalPlaceSchema(placeId=identifier, placeName=name, category=category))


@pytest.fixture
def anchor_case(mocker):
    """Default to distinct arrival and departure airports and named hotels."""
    request = CourseRequestSchema.model_validate({
        'userId': 'c1ec5d43-f18c-4a82-b30b-f636f324ac33', 'language': 'ko', 'mbti': 'INFP',
        'tripCondition': {
            'destinationCountry': '일본', 'destinationCity': '도쿄',
            'totalDays': 4, 'startDate': '2027-01-01', 'budget': 2000000,
        },
    })
    destination = Destination('일본', city_name='Tokyo')
    provider = mocker.Mock()
    provider.search_airport_candidate = AsyncMock(side_effect=lambda candidate, _: (
        place(candidate.iata_code, candidate.name, 'international_airport')
    ))
    provider.search_lodging = AsyncMock(side_effect=lambda candidate, _: (
        place(candidate.name.lower().replace(' ', '-'), candidate.name, 'hotel')
    ))
    return request, destination, provider


@pytest.mark.asyncio
async def test_separate_airports_and_nightly_stays_reuse_verified_search(anchor_case):
    request, destination, provider = anchor_case
    eastern_alias = HOTEL_EAST.model_copy(update={'name': 'tokyo  east hotel', 'display_name': '도쿄 동쪽 호텔'})
    candidates = {
        0: AnchorCandidates(arrival_airports=[NARITA], departure_airports=[NARITA], lodgings=[HOTEL_EAST]),
        1: AnchorCandidates(arrival_airports=[HANEDA], departure_airports=[NARITA], lodgings=[eastern_alias]),
        2: AnchorCandidates(lodgings=[HOTEL_WEST]),
        3: AnchorCandidates(departure_airports=[HANEDA], lodgings=[NamedLodgingCandidate(name='Last Day Hotel')]),
        4: AnchorCandidates(lodgings=[NamedLodgingCandidate(name='After Trip Hotel')]),
    }
    result = await resolve_course_anchors(request, destination, candidates, provider, arrival_airport_required=True, departure_airport_required=True)
    assert (result.arrival_airport.place.placeId, result.departure_airport.place.placeId) == ('NRT', 'HND')
    assert {day: venue.place.placeId for day, venue in result.lodgings.items()} == {
        0: 'tokyo-east-hotel', 1: 'tokyo-east-hotel', 2: 'tokyo-west-hotel',
    }
    assert [result.lodgings[day].place.placeName for day in range(3)] == [
        '도쿄 이스트 호텔', '도쿄 동쪽 호텔', '도쿄 웨스트 호텔',
    ]
    assert provider.search_airport_candidate.await_count == 2
    assert provider.search_lodging.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize('airports_required', [False, True])
async def test_single_day_applies_both_eligible_airport_roles_but_never_lodging(anchor_case, airports_required):
    request, destination, provider = anchor_case
    request.tripCondition.totalDays = 1
    result = await resolve_course_anchors(
        request, destination,
        {0: AnchorCandidates(arrival_airports=[NARITA], departure_airports=[NARITA], lodgings=[HOTEL_EAST])},
        provider, arrival_airport_required=airports_required, departure_airport_required=airports_required,
    )
    if airports_required:
        assert result.arrival_airport.place.placeId == result.departure_airport.place.placeId == 'NRT'
        provider.search_airport_candidate.assert_awaited_once()
    else:
        assert result == ResolvedCourseAnchors()
        provider.search_airport_candidate.assert_not_awaited()
    assert result.lodgings == {}
    provider.search_lodging.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_candidates_are_bounded_and_keep_other_roles(anchor_case):
    request, destination, provider = anchor_case

    def look_up_hotel(candidate, _):
        if candidate.name == HOTEL_EAST.name:
            raise TimeoutError
        return place('unusable id', candidate.name, 'hotel')

    provider.search_lodging.side_effect = look_up_hotel
    provider.search_airport_candidate.side_effect = [
        place('station', 'Wrong category', 'train_station'),
        place('NRT', 'Narita', 'airport'),
    ]
    result = await resolve_course_anchors(
        request, destination, {0: AnchorCandidates(arrival_airports=[HANEDA, NARITA], lodgings=[HOTEL_EAST, HOTEL_WEST])},
        provider, arrival_airport_required=True, departure_airport_required=True,
    )
    assert result.arrival_airport.place.placeId == 'NRT'
    assert result.departure_airport is None
    assert result.lodgings == {}
    assert [call.args[0].iata_code for call in provider.search_airport_candidate.await_args_list] == ['HND', 'NRT']
    assert [call.args[0].name for call in provider.search_lodging.await_args_list] == [HOTEL_EAST.name, HOTEL_WEST.name]


@pytest.mark.asyncio
async def test_expired_selection_budget_never_starts_optional_requests(anchor_case):
    request, destination, provider = anchor_case
    result = await resolve_course_anchors(
        request, destination, {0: AnchorCandidates(arrival_airports=[NARITA], lodgings=[HOTEL_EAST])},
        provider, arrival_airport_required=True, departure_airport_required=True, deadline=asyncio.get_running_loop().time() - 1,
    )
    assert result == ResolvedCourseAnchors()
    provider.search_airport_candidate.assert_not_awaited()
    provider.search_lodging.assert_not_awaited()


@pytest.mark.asyncio
async def test_timeout_keeps_completed_peer_and_joins_stalled_lookup(anchor_case):
    request, destination, provider = anchor_case
    stopped = asyncio.Event()

    async def stalled(*_, **__):
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    provider.search_airport_candidate.side_effect = stalled
    result = await asyncio.wait_for(resolve_course_anchors(
        request, destination, {0: AnchorCandidates(arrival_airports=[NARITA, HANEDA], lodgings=[HOTEL_EAST])},
        provider, arrival_airport_required=True, departure_airport_required=True, deadline=asyncio.get_running_loop().time() + .1,
    ), timeout=1)
    assert stopped.is_set()
    assert result.arrival_airport is None
    assert result.lodgings[0].place.placeName == HOTEL_EAST.display_name
    provider.search_airport_candidate.assert_awaited_once()


@pytest.mark.asyncio
async def test_client_cancellation_propagates_after_optional_tasks_join(anchor_case):
    request, destination, provider = anchor_case
    started = set()
    finished = set()
    entered = asyncio.Event()

    async def stalled(candidate, _):
        started.add(candidate.name)
        if len(started) == 2:
            entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            finished.add(candidate.name)

    provider.search_airport_candidate.side_effect = stalled
    provider.search_lodging.side_effect = stalled
    candidates = {
        0: AnchorCandidates(arrival_airports=[NARITA], lodgings=[HOTEL_EAST]),
        1: AnchorCandidates(lodgings=[HOTEL_EAST]),
    }
    task = asyncio.create_task(resolve_course_anchors(request, destination, candidates, provider, arrival_airport_required=True, departure_airport_required=True))
    await asyncio.wait_for(entered.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=1)
    assert finished == started == {NARITA.name, HOTEL_EAST.name}
    provider.search_lodging.assert_awaited_once()
