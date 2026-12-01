"""Guard the Text Search IDs-only mask and actual-send cost counters."""

import pytest

from app.services.maps_cost import MapsCostMetrics, classify_maps_sku

SEARCH_URL = 'https://places.googleapis.com/v1/places:searchText'


@pytest.mark.parametrize('method,url,options', [
    ('GET', SEARCH_URL, {'headers': {'X-Goog-FieldMask': 'places.id'}}),
    ('POST', 'https://places.googleapis.com.evil.example/v1/places:searchText', {'headers': {'X-Goog-FieldMask': 'places.id'}}),
    ('POST', SEARCH_URL, {'headers': {'X-Goog-FieldMask': 'places.id,places.location'}}),
    ('POST', SEARCH_URL, {'headers': {}}),
    ('POST', SEARCH_URL, {'headers': {'X-Goog-FieldMask': 'places.id', 'x-goog-fieldmask': 'places.location'}}),
    ('POST', SEARCH_URL, {'headers': {'X-Goog-FieldMask': 'places.id'}, 'params': {'fields': 'places.location'}}),
    ('POST', SEARCH_URL + '?fields=places.location', {'headers': {'X-Goog-FieldMask': 'places.id'}}),
])
def test_non_id_only_or_conflicting_requests_are_unpriced(method, url, options):
    assert classify_maps_sku(method, url, options) == 'unknown'


def test_metrics_count_actual_sends_and_cache_hits_separately():
    metrics = MapsCostMetrics()
    sku = classify_maps_sku('POST', SEARCH_URL, {'headers': {'x-goog-fieldmask': 'places.id'}})
    assert sku == 'text_search_ids'
    metrics.record_call(sku)
    metrics.record_request(sku)
    metrics.record_response(sku, 200)
    metrics.record_call(sku)
    metrics.record_cache_hit(sku)
    metrics.record_call(sku)
    metrics.record_request(sku)
    metrics.record_response(sku, 503)
    metrics.record_error(sku)
    before = metrics.snapshot()
    assert before['estimate_complete']
    assert before['skus'][sku] == {
        'wrapper_calls': 3, 'requests': 2, 'responses_200': 1, 'errors': 1, 'cache_hits': 1,
        'unit_price_usd': 0.0, 'estimated_list_cost_usd': 0.0, 'successful_list_cost_usd': 0.0,
    }
    metrics.record_call('unknown')
    assert metrics.snapshot()['estimate_complete']
    metrics.record_request('unknown')
    metrics.record_error('unknown')
    after = metrics.snapshot()
    assert after['estimated_list_cost_usd'] == 0 and not after['estimate_complete']
    assert after['skus']['unknown']['unit_price_usd'] is None
    assert after['skus']['unknown']['estimated_list_cost_usd'] is None
    assert 'unknown' not in before['skus']
