"""Named lodging uses the free ID lookup with an independent visit role."""

import httpx
import pytest

from app.agent.course_state import Candidate
from app.agent.tools.verified_maps import (
    Destination,
    MapsProviderError,
    VerifiedMapsProvider,
)
from app.schemas.course import StopSchema
from app.schemas.course_anchors import NamedLodgingCandidate
from tests.test_verified_maps import search_body, search_response


@pytest.fixture
def destination() -> Destination:
    return Destination('대한민국', city_name='서울')


@pytest.mark.asyncio
async def test_named_lodging_uses_leading_id_with_no_details_lookup(destination):
    calls = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(search_body(request))
        return search_response('hotel-id', 'other-hotel-id')

    proposal = NamedLodgingCandidate(name='Seoul Hotel', display_name='서울호텔')
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        lodging = await provider.search_lodging(proposal, destination)
        assert await provider.search_lodging(proposal, destination) == lodging

    assert calls == [{'textQuery': 'Seoul Hotel, 서울, 대한민국', 'languageCode': 'ko', 'pageSize': 5}]
    assert lodging.place.placeId == 'hotel-id'
    assert set(provider.metrics.snapshot()['skus']) == {'text_search_ids'}
    stop = StopSchema(sequence=6, stayMinutes=30, memo='', reason='', cost=100_000, place=lodging.place)
    wire = stop.model_dump(by_alias=True, context={'public_response': True})
    assert wire['place'] == {'placeId': 'hotel-id', 'placeName': proposal.display_name, 'category': 'LODGING'}
    assert wire['cost'] == 100_000


@pytest.mark.asyncio
async def test_lodging_display_name_cannot_replace_an_unmatched_search_name(destination):
    def respond(request: httpx.Request) -> httpx.Response:
        assert search_body(request)['textQuery'] == 'Seoul Hotel, 서울, 대한민국'
        return search_response()

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        with pytest.raises(MapsProviderError) as error:
            await provider.search_lodging(NamedLodgingCandidate(name='Seoul Hotel', display_name='서울 호텔'), destination)
    assert error.value.kind == 'not_found'


@pytest.mark.asyncio
async def test_lodging_does_not_fill_a_sightseeing_or_meal_role(destination):
    def respond(request: httpx.Request) -> httpx.Response:
        pytest.fail('An unsuitable lodging role should fail before a Maps query')

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        with pytest.raises(ValueError, match='Unsupported course visit category'):
            await provider.search(Candidate.model_construct(name='서울 호텔', category='LODGING'), destination)
        with pytest.raises(ValueError, match='Lodging cannot fill a meal slot'):
            await provider.search_lodging(Candidate.model_construct(name='서울 호텔', category='LODGING', meal='lunch'), destination)
