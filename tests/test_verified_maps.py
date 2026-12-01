"""Exercise the actual ID-only Places request and its bounded recovery."""

import asyncio
import json

import httpx
import pytest

from app.agent.course_state import Candidate
from app.agent.tools.verified_maps import (
    Destination,
    MapsProviderError,
    VerifiedMapsProvider,
)


def search_body(request: httpx.Request) -> dict:
    assert request.method == 'POST'
    assert request.url.host == 'places.googleapis.com'
    assert request.url.path == '/v1/places:searchText'
    assert request.headers['X-Goog-FieldMask'] == 'places.id'
    return json.loads(request.content)


def search_response(*identifiers: str) -> httpx.Response:
    return httpx.Response(200, json={'places': [{'id': value} for value in identifiers]})


@pytest.fixture
def destination() -> Destination:
    return Destination('일본', city_name='도쿄')


@pytest.mark.asyncio
@pytest.mark.parametrize(('display_name', 'expected_name'), [
    ('도쿄 국립박물관', '도쿄 국립박물관'),
    ('Tokyo National Museum', '東京国立博物館'),
    ('', '東京国立博物館'),
])
async def test_scoped_search_names_are_independent_of_display_name(destination, display_name, expected_name):
    bodies = []

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(search_body(request))
        # The provider is intentionally insensitive to fields outside its mask.
        return httpx.Response(200, json={'places': [
            {'id': 'shared-id', 'types': ['hospital'], 'location': {'latitude': 1, 'longitude': 1}},
            {'id': 'alternative-id'},
        ]})

    candidate = Candidate(
        name='東京国立博物館', english_name='Tokyo National Museum',
        display_name=display_name, category='museum',
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        venue = await provider.search(candidate, destination)

    assert {(body['textQuery'], body['languageCode'], body['pageSize']) for body in bodies} == {
        ('東京国立博物館, 도쿄, 일본', 'ko', 5),
        ('Tokyo National Museum, 도쿄, 일본', 'en', 5),
    }
    assert all(set(body) == {'textQuery', 'languageCode', 'pageSize'} for body in bodies)
    assert venue.place.placeId == 'shared-id'
    assert venue.place.placeName == expected_name
    assert venue.place.category == 'museum'
    metrics = provider.metrics.snapshot()
    assert set(metrics['skus']) == {'text_search_ids'}
    assert metrics['skus']['text_search_ids']['requests'] == 2
    assert metrics['estimated_list_cost_usd'] == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize('alternate', [(), ('wrong-id', 'same-lower-id')])
async def test_alias_missing_or_disagreeing_leading_id_never_selects_shared_lower_hit(destination, alternate):
    def respond(request: httpx.Request) -> httpx.Response:
        language = search_body(request)['languageCode']
        return search_response('leading-id', 'same-lower-id') if language == 'ko' else search_response(*alternate)

    candidate = Candidate(name='전망대', english_name='City Observation Deck', category='observation_deck')
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        with pytest.raises(ValueError, match='leading Google Maps ID'):
            await provider.search(candidate, destination)


@pytest.mark.asyncio
@pytest.mark.parametrize(('category', 'meal'), [
    ('hospital', 'none'), ('train_station', 'none'), ('locality', 'none'),
    ('breakfast_restaurant', 'dinner'), ('cafe', 'lunch'),
])
async def test_unsupported_proposed_type_never_consumes_a_search(destination, category, meal):
    def respond(request: httpx.Request) -> httpx.Response:
        pytest.fail('An unsuitable proposal should fail before a Maps query')

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        with pytest.raises(ValueError, match='Unsupported course visit category'):
            await provider.search(Candidate(name='후보', category=category, meal=meal), destination)


@pytest.mark.asyncio
async def test_same_spelling_and_concurrent_role_variants_share_one_http_request(destination):
    calls = 0

    async def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        assert search_body(request)['textQuery'] == 'Tokyo Diner, 도쿄, 일본'
        calls += 1
        await asyncio.sleep(0)
        return search_response('diner-id', 'diner-id')

    base = Candidate(name='Tokyo Diner', english_name='TOKYO  DINER', category='restaurant', meal='lunch')
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        a, b = await asyncio.gather(
            provider.search(base, destination),
            provider.search(base.model_copy(update={'meal': 'dinner'}), destination),
        )
    assert a == b
    assert calls == 1
    counts = provider.metrics.snapshot()['skus']['text_search_ids']
    assert (counts['wrapper_calls'], counts['requests'], counts['cache_hits']) == (2, 1, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize('status', [429, 503])
async def test_transient_http_failure_retries_once_and_only_success_is_cached(destination, status):
    calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        search_body(request)
        calls += 1
        if calls <= 2:
            return httpx.Response(status)
        return search_response('recovered-id')

    candidate = Candidate(name='우에노 공원', category='park')
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        with pytest.raises(MapsProviderError) as failure:
            await provider.search(candidate, destination)
        assert failure.value.transient and failure.value.status_code == status
        recovered = await provider.search(candidate, destination)
        assert recovered.place.placeId == 'recovered-id'
        assert await provider.search(candidate, destination) == recovered
    counts = provider.metrics.snapshot()['skus']['text_search_ids']
    assert (calls, counts['responses_200'], counts['errors'], counts['cache_hits']) == (3, 1, 2, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(('status', 'kind'), [(400, 'invalid'), (401, 'unauthorized'), (403, 'unauthorized')])
async def test_global_request_errors_are_sanitized_and_not_retried(destination, status, kind):
    calls = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(search_body(request))
        return httpx.Response(status, json={'error': 'provider failure containing private request metadata'})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        with pytest.raises(MapsProviderError) as failure:
            await provider.search(Candidate(name='공원', category='park'), destination)
    assert failure.value.kind == kind and failure.value.status_code == status
    assert 'private' not in str(failure.value)
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(('payload', 'error_kind'), [
    ({'places': None}, 'invalid'), ({'error': 'unexpected'}, 'invalid'),
    ({'places': [{'id': '../unexpected'}, {'id': 'real-lower-id'}]}, 'place_data'),
])
async def test_invalid_success_payload_is_not_cached_and_never_selects_lesser_hit(destination, payload, error_kind):
    calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        search_body(request)
        calls += 1
        if calls == 1:
            return httpx.Response(200, json=payload)
        return search_response('new-id')

    candidate = Candidate(name='장소', category='park')
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        with pytest.raises(MapsProviderError) as failure:
            await provider.search(candidate, destination)
        assert failure.value.kind == error_kind
        assert (await provider.search(candidate, destination)).place.placeId == 'new-id'
    assert calls == 2
    counts = provider.metrics.snapshot()['skus']['text_search_ids']
    assert (counts['responses_200'], counts['errors'], counts['cache_hits']) == (2, 1, 0)


@pytest.mark.asyncio
async def test_cancellation_of_waiters_and_in_flight_search_counts_only_sent_requests(destination):
    started = asyncio.Event()
    calls = 0

    async def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        search_body(request)
        calls += 1
        if calls == 1:
            started.set()
            await asyncio.Event().wait()
        return search_response('recovered-id')

    candidate = Candidate(name='장소', category='park')
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline', concurrency=1)
        active = asyncio.create_task(provider.search(candidate, destination))
        await started.wait()
        same_query = asyncio.create_task(provider.search(candidate, destination))
        different_query = asyncio.create_task(provider.search(
            candidate.model_copy(update={'name': '다른 장소'}), destination,
        ))
        await asyncio.sleep(0)
        for task in (same_query, different_query, active):
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert calls == 1
        assert (await provider.search(candidate, destination)).place.placeId == 'recovered-id'
    counts = provider.metrics.snapshot()['skus']['text_search_ids']
    assert (counts['requests'], counts['responses_200'], counts['errors']) == (2, 1, 1)


@pytest.mark.parametrize('language', [None, '', 'english', 'en_US', 'en,ko', 'ko\n'])
def test_invalid_provider_language_is_rejected_before_client_creation(language, mocker):
    client = mocker.patch('app.agent.tools.verified_maps.httpx.AsyncClient')
    with pytest.raises(ValueError, match='Invalid Maps language code'):
        VerifiedMapsProvider(api_key='offline', language=language)
    client.assert_not_called()


@pytest.mark.asyncio
async def test_whitespace_only_name_never_searches_the_destination_by_itself(destination):
    def respond(request: httpx.Request) -> httpx.Response:
        pytest.fail('A blank candidate name must not issue a place search')

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        with pytest.raises(ValueError, match='Place name is blank'):
            await provider.search(Candidate(name='　 ', category='museum'), destination)
