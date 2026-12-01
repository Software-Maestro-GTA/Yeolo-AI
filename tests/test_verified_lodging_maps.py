"""Named lodging uses the free ID lookup with an independent visit role."""

import httpx
import pytest

from app.agent.course_state import Candidate
from app.agent.tools.verified_maps import Destination, VerifiedMapsProvider
from app.schemas.course import StopSchema
from app.schemas.course_anchors import NamedLodgingCandidate
from tests.test_verified_maps import search_body, search_response


@pytest.fixture
def destination() -> Destination:
    return Destination('대한민국', city_name='서울')


@pytest.mark.asyncio
@pytest.mark.parametrize('alias', ['', 'Seoul Hotel'])
async def test_named_lodging_uses_leading_id_with_no_details_lookup(destination, alias):
    calls = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(search_body(request))
        return search_response('hotel-id', 'other-hotel-id')

    proposal = NamedLodgingCandidate(name='서울 호텔', english_name=alias, display_name='서울호텔')
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        lodging = await provider.search_lodging(proposal, destination)
        assert await provider.search_lodging(proposal, destination) == lodging

    assert calls[0]['textQuery'] == '서울 호텔, 서울, 대한민국'
    if alias:
        assert {body['textQuery'] for body in calls} == {'서울 호텔, 서울, 대한민국', 'Seoul Hotel, 서울, 대한민국'}
    assert len(calls) == (2 if alias else 1)
    assert lodging.place.placeId == 'hotel-id'
    assert set(provider.metrics.snapshot()['skus']) == {'text_search_ids'}
    stop = StopSchema(sequence=6, stayMinutes=30, memo='', reason='', cost=100_000, place=lodging.place)
    wire = stop.model_dump(by_alias=True, context={'public_response': True})
    assert wire['place'] == {'placeId': 'hotel-id', 'placeName': proposal.display_name, 'category': 'LODGING'}
    assert wire['cost'] == 100_000


@pytest.mark.asyncio
async def test_conflicting_hotel_alias_cannot_select_another_property(destination):
    def respond(request: httpx.Request) -> httpx.Response:
        query = search_body(request)['textQuery']
        if query.startswith('서울 호텔'):
            return search_response('hotel-id', 'different-hotel-id')
        return search_response('different-hotel-id', 'hotel-id')

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        with pytest.raises(ValueError, match='leading Google Maps ID'):
            await provider.search_lodging(NamedLodgingCandidate(name='서울 호텔', english_name='Seoul Hotel'), destination)


@pytest.mark.asyncio
async def test_lodging_does_not_fill_a_sightseeing_or_meal_role(destination):
    def respond(request: httpx.Request) -> httpx.Response:
        pytest.fail('An unsuitable lodging role should fail before a Maps query')

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        with pytest.raises(ValueError, match='Unsupported course visit category'):
            await provider.search(Candidate(name='서울 호텔', category='hotel'), destination)
        with pytest.raises(ValueError, match='Lodging cannot fill a meal slot'):
            await provider.search_lodging(Candidate(name='서울 호텔', category='hotel', meal='lunch'), destination)
