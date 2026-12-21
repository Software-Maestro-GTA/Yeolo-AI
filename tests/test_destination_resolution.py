"""Use BE destination labels without Maps calls or country lookup."""

import httpx
import pytest

from app.agent.tools.verified_maps import VerifiedMapsProvider


def _no_http(request: httpx.Request) -> httpx.Response:
    pytest.fail('Resolving destination labels must not call Maps')


@pytest.mark.asyncio
@pytest.mark.parametrize(('country', 'city', 'cleaned_country', 'cleaned_city'), [
    ('대한민국', '서울', '대한민국', '서울'),
    ('Japan', '東京都', 'Japan', '東京都'),
    ('ＪＰ', '  Tokyo　Metropolis ', 'JP', 'Tokyo Metropolis'),
    ('  New　Country Label ', '새로운 도시', 'New Country Label', '새로운 도시'),
])
async def test_resolving_destination_preserves_be_labels(country, city, cleaned_country, cleaned_city):
    async with httpx.AsyncClient(transport=httpx.MockTransport(_no_http)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        resolved = await provider.resolve_destination(country, city)
    assert resolved.country_name == cleaned_country
    assert resolved.city_name == cleaned_city
    assert resolved.search_region_name == ''
    assert provider.metrics.snapshot()['skus'] == {}
