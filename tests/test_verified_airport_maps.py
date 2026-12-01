"""Airport lookup correlates the leading name and IATA results with ID-only requests."""

import asyncio

import httpx
import pytest

from app.agent.tools.verified_maps import (
    Destination,
    MapsProviderError,
    VerifiedMapsProvider,
)
from app.schemas.course import PlaceSchema, StopSchema
from app.schemas.course_anchors import AirportCandidate
from tests.test_verified_maps import search_body, search_response


@pytest.fixture
def airport_candidate() -> AirportCandidate:
    return AirportCandidate(name='成田国際空港', english_name='Narita International Airport', iata_code='NRT')


@pytest.fixture
def airport_destination() -> Destination:
    return Destination('일본', city_name='도쿄')


@pytest.mark.asyncio
@pytest.mark.parametrize('country_label', ['일본', 'Japan', 'New Country Label'])
async def test_airport_lookup_resolves_only_ids_and_reuses_matches(airport_candidate, country_label):
    calls = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(search_body(request))
        return search_response('airport-id')

    candidate = airport_candidate.model_copy(update={'display_name': '나리타 국제공항'})
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        destination = await provider.resolve_destination(country_label, '도쿄')
        airport = await provider.search_airport_candidate(candidate, destination)
        assert await provider.search_airport_candidate(candidate, destination) == airport

    assert {(body['textQuery'], body['languageCode']) for body in calls} == {
        (f'成田国際空港, 도쿄, {country_label}', 'ko'),
        (f'NRT airport, {country_label}', 'en'),
    }
    assert len(calls) == 2
    assert airport is not None
    stop = StopSchema(sequence=1, stayMinutes=30, memo='', reason='', cost=0, place=airport.place)
    public_place = stop.model_dump(by_alias=True, context={'public_response': True})['place']
    assert public_place == {'placeId': 'airport-id', 'placeName': candidate.display_name, 'category': 'AIRPORT'}
    assert PlaceSchema.model_validate(public_place).category == 'AIRPORT'
    assert set(provider.metrics.snapshot()['skus']) == {'text_search_ids'}


@pytest.mark.asyncio
@pytest.mark.parametrize('code_ids', [(), ('airport-other', 'airport-shared')])
async def test_airport_name_and_code_must_agree_on_the_leading_hit(airport_candidate, airport_destination, code_ids):
    def respond(request: httpx.Request) -> httpx.Response:
        query = search_body(request)['textQuery']
        if query == 'NRT airport, 일본':
            return search_response(*code_ids)
        return search_response('airport-shared', 'airport-other')

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        assert await provider.search_airport_candidate(airport_candidate, airport_destination) is None


@pytest.mark.asyncio
async def test_name_alias_can_resolve_an_airport_ranked_below_a_terminal(airport_candidate, airport_destination):
    queries = []

    def respond(request: httpx.Request) -> httpx.Response:
        body = search_body(request)
        queries.append(body['textQuery'])
        if body['languageCode'] == 'ko':
            return search_response('terminal-id', 'airport-id')
        return search_response('airport-id')

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        airport = await provider.search_airport_candidate(airport_candidate, airport_destination)

    assert set(queries) == {'成田国際空港, 도쿄, 일본', 'NRT airport, 일본', 'Narita International Airport, 도쿄, 일본'}
    assert airport is not None and airport.place.placeId == 'airport-id'
    assert airport.place.placeName == airport_candidate.english_name


@pytest.mark.asyncio
async def test_airport_provider_permission_failure_is_observable(airport_candidate, airport_destination):
    def respond(request: httpx.Request) -> httpx.Response:
        search_body(request)
        return httpx.Response(403, json={'error': 'raw private provider error'})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        with pytest.raises(MapsProviderError) as failure:
            await provider.search_airport_candidate(airport_candidate, airport_destination)
    assert failure.value.kind == 'unauthorized'
    assert 'raw private provider error' not in str(failure.value)


@pytest.mark.asyncio
async def test_airport_cancellation_joins_both_searches(airport_candidate, airport_destination):
    both_started = asyncio.Event()
    started = finished = 0

    async def respond(request: httpx.Request) -> httpx.Response:
        nonlocal started, finished
        search_body(request)
        started += 1
        if started == 2:
            both_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            finished += 1

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        task = asyncio.create_task(provider.search_airport_candidate(airport_candidate, airport_destination))
        await asyncio.wait_for(both_started.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert started == finished == 2
        assert provider.metrics.snapshot()['skus']['text_search_ids']['requests'] == 2


@pytest.mark.asyncio
async def test_generated_airport_name_cannot_bind_a_different_iata_airport(airport_destination):
    candidate = AirportCandidate(name='하네다 공항', english_name='Haneda Airport', iata_code='NRT')
    queries = []

    def respond(request: httpx.Request) -> httpx.Response:
        query = search_body(request)['textQuery']
        queries.append(query)
        if query == 'NRT airport, 일본':
            return search_response('narita-id')
        return search_response('haneda-id', 'narita-id')

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        assert await provider.search_airport_candidate(candidate, airport_destination) is None

    assert set(queries) == {'하네다 공항, 도쿄, 일본', 'Haneda Airport, 도쿄, 일본', 'NRT airport, 일본'}
