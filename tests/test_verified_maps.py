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
    VerifiedPlace,
)
from app.schemas.course_anchors import AirportCandidate, NamedLodgingCandidate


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
    ('Tokyo National Museum', 'Tokyo National Museum'),
    ('도쿄 국립박물관 TNM', '도쿄 국립박물관 TNM'),
    (None, '東京国立博物館'),
    ('', '東京国立博物館'),
    ('가' * 161, '東京国立博物館'),
])
async def test_search_uses_only_scoped_name_and_returns_display_label(destination, display_name, expected_name):
    bodies = []

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(search_body(request))
        # The provider is intentionally insensitive to fields outside its mask.
        return httpx.Response(200, json={'places': [
            {'id': 'shared-id', 'types': ['hospital'], 'location': {'latitude': 1, 'longitude': 1}},
            {'id': 'alternative-id'},
        ]})

    candidate = Candidate(name='東京国立博物館', display_name=display_name, category='CULTURE')
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        venue = await provider.search(candidate, destination)

    assert bodies == [{'textQuery': '東京国立博物館, 도쿄, 일본', 'languageCode': 'ko', 'pageSize': 5}]
    assert venue.place.placeId == 'shared-id'
    assert venue.place.placeName == expected_name
    assert venue.place.category == 'CULTURE'
    metrics = provider.metrics.snapshot()
    assert set(metrics['skus']) == {'text_search_ids'}
    assert metrics['skus']['text_search_ids']['requests'] == 1
    assert metrics['estimated_list_cost_usd'] == 0.0


@pytest.mark.asyncio
async def test_unmatched_name_never_searches_the_display_label(destination):
    queries = []

    def respond(request: httpx.Request) -> httpx.Response:
        queries.append(search_body(request)['textQuery'])
        return search_response()

    candidate = Candidate(name='City Observation Deck', display_name='전망대', category='SPOT')
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        with pytest.raises(MapsProviderError) as error:
            await provider.search(candidate, destination)
    assert error.value.kind == 'not_found'
    assert queries == ['City Observation Deck, 도쿄, 일본']


@pytest.mark.asyncio
@pytest.mark.parametrize(('category', 'meal'), [
    ('hospital', 'none'), ('train_station', 'none'), ('locality', 'none'), ('museum', 'none'),
    ('AIRPORT', 'none'), ('LODGING', 'none'), ('CULTURE', 'lunch'), ('NATURE', 'dinner'),
    ('SPOT', 'breakfast'), ('FOOD', 'snack'),
])
async def test_unsupported_proposed_type_never_consumes_a_search(destination, category, meal):
    def respond(request: httpx.Request) -> httpx.Response:
        pytest.fail('An unsuitable proposal should fail before a Maps query')

    # Exercise the adapter boundary independently of Candidate model validation.
    proposal = Candidate.model_construct(name='후보', category=category, meal=meal)
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        with pytest.raises(ValueError, match='Unsupported course visit category'):
            await provider.search(proposal, destination)


@pytest.mark.asyncio
@pytest.mark.parametrize(('category', 'meal'), [
    ('FOOD', 'breakfast'), ('CAFE', 'breakfast'), ('SPOT', 'none'),
    ('CULTURE', 'none'), ('NATURE', 'none'), ('ACTIVITY', 'none'), ('NIGHTLIFE', 'none'),
])
async def test_visit_codes_reach_id_search_and_keep_their_category(destination, category, meal):
    def respond(request: httpx.Request) -> httpx.Response:
        assert search_body(request)['textQuery'] == '방문 장소, 도쿄, 일본'
        return search_response('visit-id')

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        venue = await provider.search(Candidate(name='방문 장소', category=category, meal=meal), destination)
    assert (venue.place.placeId, venue.place.category) == ('visit-id', category)


@pytest.mark.asyncio
async def test_concurrent_meals_share_search_name_but_verify_each_display_name(destination):
    queries = []

    async def respond(request: httpx.Request) -> httpx.Response:
        body = search_body(request)
        queries.append(body.pop('textQuery'))
        assert body == {
            'languageCode': 'ko', 'pageSize': 5,
            'includedType': 'restaurant', 'strictTypeFiltering': True,
        }
        await asyncio.sleep(0)
        return search_response('diner-id', 'diner-id')

    base = Candidate(name='Tokyo Diner', display_name='도쿄 다이너', category='FOOD', meal='lunch')
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        a, b = await asyncio.gather(
            provider.search(base, destination),
            provider.search(base.model_copy(update={'meal': 'dinner', 'display_name': '도쿄 식당'}), destination),
        )
    assert a.place.placeId == b.place.placeId == 'diner-id'
    assert (a.place.placeName, b.place.placeName) == ('도쿄 다이너', '도쿄 식당')
    assert sorted(queries) == ['Tokyo Diner, 도쿄, 일본', '도쿄 다이너, 도쿄, 일본', '도쿄 식당, 도쿄, 일본']
    counts = provider.metrics.snapshot()['skus']['text_search_ids']
    assert (counts['wrapper_calls'], counts['requests'], counts['cache_hits']) == (4, 3, 1)


async def search_dinner(
    destination: Destination, local: tuple[str, ...], display: tuple[str, ...],
) -> VerifiedPlace:
    async def respond(request: httpx.Request) -> httpx.Response:
        query = search_body(request)['textQuery']
        if query == 'Teuchi Soba Kikyouya, 도쿄, 일본':
            return search_response(*local)
        assert query == '기쿄야 소바, 도쿄, 일본'
        return search_response(*display)

    candidate = Candidate(name='Teuchi Soba Kikyouya', display_name='기쿄야 소바', category='FOOD', meal='dinner')
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        venue = await provider.search(candidate, destination)
    assert provider.metrics.snapshot()['skus']['text_search_ids']['requests'] == 2
    return venue


@pytest.mark.asyncio
@pytest.mark.parametrize(('local', 'display', 'match', 'rank'), [
    (('first', 'other'), ('first', 'second'), 'exact', 0),
    (('first', 'other'), ('second', 'other', 'first'), 'overlap', 1),
    (('other', 'first'), ('first',), 'overlap', 1),
    (('first',), (), 'local_only', 2),
    ((), ('first',), 'display_only', 3),
])
async def test_meal_match_rank_uses_the_two_existing_searches(destination, local, display, match, rank):
    venue = await search_dinner(destination, local, display)
    assert (venue.place.placeId, venue.place.placeName) == ('first', '기쿄야 소바')
    assert (venue.match_kind, venue.match_rank) == (match, rank)


@pytest.mark.asyncio
@pytest.mark.parametrize(('local', 'display', 'reason'), [
    ((), (), 'both_names_not_found'),
    (('first',), ('other',), 'place_id_mismatch'),
    (('first', 'other'), ('other', 'first'), 'ambiguous_match'),
    (('first',), ('other', 'second', 'third', 'first'), 'ambiguous_match'),
    (('first', 'common'), ('other', 'common'), 'ambiguous_match'),
])
async def test_meals_reject_conflicting_or_weak_matches(destination, local, display, reason):
    with pytest.raises(MapsProviderError) as failure:
        await search_dinner(destination, local, display)
    assert failure.value.kind == 'not_found'
    assert failure.value.reason == reason


@pytest.mark.asyncio
@pytest.mark.parametrize('meal', ['lunch', 'dinner'])
async def test_meal_cafe_always_filters_by_cafe_and_can_use_overlap(destination, meal):
    def respond(request: httpx.Request) -> httpx.Response:
        body = search_body(request)
        assert body['includedType'] == 'cafe' and body['strictTypeFiltering'] is True
        return search_response('other', 'brunch') if body['textQuery'].startswith('Sunrise,') else search_response('brunch')

    candidate = Candidate(
        name='Sunrise', display_name='선라이즈', category='CAFE', meal=meal, meal_menu='토마토 파스타',
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        venue = await provider.search(candidate, destination)
    assert (venue.place.placeId, venue.place.category, venue.match_kind) == ('brunch', 'CAFE', 'overlap')


@pytest.mark.asyncio
async def test_optional_cafe_does_not_inherit_one_sided_meal_fallback(destination):
    def respond(request: httpx.Request) -> httpx.Response:
        return search_response('cafe') if search_body(request)['textQuery'].startswith('Sunrise,') else search_response()

    candidate = Candidate(name='Sunrise', display_name='선라이즈', category='CAFE')
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        with pytest.raises(MapsProviderError) as failure:
            await provider.search(candidate, destination)
    assert failure.value.reason == 'display_name_not_found'


@pytest.mark.asyncio
async def test_meal_does_not_misinterpret_timeout_as_empty_result(destination):
    def respond(request: httpx.Request) -> httpx.Response:
        if search_body(request)['textQuery'].startswith('Diner,'):
            return search_response('local')
        raise httpx.ReadTimeout('timeout')

    candidate = Candidate(name='Diner', display_name='다이너', category='FOOD', meal='lunch')
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        with pytest.raises(MapsProviderError) as failure:
            await provider.search(candidate, destination)
    assert failure.value.transient and failure.value.reason == 'maps_timeout'
    assert provider.metrics.snapshot()['skus']['text_search_ids']['requests'] == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(('name', 'label', 'strict_cafe'), [
    ('Kayaba Coffee', '카야바 커피', True),
    ('Clair', '클레르 카페', True),
    ('Sunrise Bakery', '선라이즈 베이커리', False),
])
async def test_cafe_checks_both_labels_but_does_not_require_all_dessert_shops_to_be_cafes(name, label, strict_cafe):
    bodies = []

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(search_body(request))
        return search_response('same')

    destination = Destination('일본', city_name='도쿄', neighborhood='야네센')
    candidate = Candidate(name=name, display_name=label, category='CAFE')
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        venue = await provider.search(candidate, destination)
    assert venue.place.placeName == label
    assert sorted(body.pop('textQuery') for body in bodies) == sorted(
        f'{term}, 야네센, 도쿄, 일본' for term in (name, label)
    )
    expected = {'languageCode': 'ko', 'pageSize': 5}
    if strict_cafe:
        expected.update(includedType='cafe', strictTypeFiltering=True)
    assert bodies == [expected, expected]


@pytest.mark.asyncio
@pytest.mark.parametrize('label', ['', 'ＤＩＮＥＲ   east', 'Diner-east', '가' * 161])
async def test_equivalent_or_missing_meal_label_has_no_extra_lookup(destination, label):
    def respond(request: httpx.Request) -> httpx.Response:
        assert search_body(request) == {
            'textQuery': 'Diner East, 도쿄, 일본', 'languageCode': 'ko', 'pageSize': 5,
            'includedType': 'restaurant', 'strictTypeFiltering': True,
        }
        return search_response('match')

    candidate = Candidate(name='Diner East', display_name=label, category='FOOD', meal='lunch')
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        assert (await provider.search(candidate, destination)).place.placeId == 'match'
    assert provider.metrics.snapshot()['skus']['text_search_ids']['wrapper_calls'] == 1


@pytest.mark.asyncio
async def test_neighborhood_and_filter_are_independent_cache_dimensions_and_do_not_affect_anchors():
    calls = []

    def respond(request: httpx.Request) -> httpx.Response:
        body = search_body(request)
        calls.append((body['textQuery'], body.get('includedType')))
        return search_response('id')

    city = Destination('미국', city_name='Springfield', search_region_name='Illinois', neighborhood='Downtown')
    diner = Candidate(name='Plaza', category='FOOD', meal='lunch')
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        await provider.search(diner, city)
        await provider.search(Candidate(name='Plaza', category='SPOT', display_name='광장'), city)
        await provider.search(diner, Destination('미국', 'Springfield', 'Illinois', 'West End'))
        await provider.search_lodging(NamedLodgingCandidate(name='Inn', display_name='여관'), city)
        await provider.search_airport_candidate(AirportCandidate(name='Airport', iata_code='SPI'), city)
    assert len(calls) == 6
    assert set(calls) == {
        ('Plaza, Downtown, Springfield, Illinois, 미국', 'restaurant'),
        ('Plaza, Downtown, Springfield, Illinois, 미국', None),
        ('Plaza, West End, Springfield, Illinois, 미국', 'restaurant'),
        ('Inn, Springfield, Illinois, 미국', None),
        ('Airport, Springfield, Illinois, 미국', None),
        ('SPI airport, 미국', None),
    }
    assert provider.metrics.snapshot()['estimated_list_cost_usd'] == 0.0


@pytest.mark.asyncio
async def test_cross_check_propagates_authorization_even_if_first_result_is_malformed(destination):
    def respond(request: httpx.Request) -> httpx.Response:
        if search_body(request)['textQuery'].startswith('Diner,'):
            return search_response('../invalid')
        return httpx.Response(403)

    candidate = Candidate(name='Diner', display_name='다이너', category='FOOD', meal='lunch')
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        with pytest.raises(MapsProviderError) as failure:
            await provider.search(candidate, destination)
    assert failure.value.kind == 'unauthorized'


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

    candidate = Candidate(name='우에노 공원', category='NATURE')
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
            await provider.search(Candidate(name='공원', category='NATURE'), destination)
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

    candidate = Candidate(name='장소', category='NATURE')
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

    candidate = Candidate(name='장소', category='NATURE')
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
            await provider.search(Candidate.model_construct(name='　 ', category='CULTURE'), destination)
