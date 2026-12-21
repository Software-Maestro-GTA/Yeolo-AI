"""Request-local Maps usage counters and public list-price estimates.

Rates are USD per request at the first paid tier, checked on 2026-10-14.
Free allowances, volume/contract discounts, taxes and LLM costs are excluded.
Attempt estimates include errors/cancellations whose actual billing is unknown.
No credentials, queries, identifiers or provider responses are retained here.
Source: https://developers.google.com/maps/billing-and-pricing/pricing
"""

from collections.abc import Mapping
from typing import Any
from urllib.parse import parse_qsl, urlsplit

PRICING_DATE = '2026-10-14'
UNIT_PRICES_USD = {'text_search_ids': 0.0}


def _mask_fields(options: dict[str, Any], query: str) -> set[str] | None:
    """Require one actual header mask and no conflicting URL/parameter mask."""
    headers = options.get('headers', {})
    if not isinstance(headers, Mapping):
        return None
    masks = [value for name, value in headers.items() if isinstance(name, str) and name.lower() == 'x-goog-fieldmask']
    if len(masks) != 1 or not isinstance(masks[0], str) or not masks[0]:
        return None
    # These APIs also accept field-mask query parameters. Their precedence with
    # duplicate headers is outside our request contract; do not underprice it.
    if any(name.lower() in {'fields', '$fields'} for name, _ in parse_qsl(query)):
        return None
    params = options.get('params', {})
    if params and not isinstance(params, Mapping):
        return None
    if isinstance(params, Mapping) and any(isinstance(name, str) and name.lower() in {'fields', '$fields'} for name in params):
        return None
    return set(masks[0].split(','))


def classify_maps_sku(method: str, url: str, options: dict[str, Any]) -> str:
    """Classify the supported actual request masks; unfamiliar requests stay unknown.

    Args:
        method: HTTP method.
        url: Provider endpoint, used for classification only.
        options: HTTP arguments including headers and JSON body.
    Returns:
        A supported SKU key or ``unknown``; input data is never stored.
    """
    endpoint = urlsplit(url)
    fields = _mask_fields(options, endpoint.query)
    if (
        method == 'POST'
        and endpoint.scheme == 'https'
        and endpoint.netloc == 'places.googleapis.com'
        and endpoint.path == '/v1/places:searchText'
        and fields == {'places.id'}
    ):
        return 'text_search_ids'
    return 'unknown'


class MapsCostMetrics:
    """Accumulate numeric counters on the request's event loop, without user data."""

    def __init__(self) -> None:
        self._counts: dict[str, dict[str, int]] = {}

    def _increment(self, sku: str, counter: str) -> None:
        bucket = self._counts.setdefault(sku, dict.fromkeys(('wrapper_calls', 'requests', 'responses_200', 'errors', 'cache_hits'), 0))
        bucket[counter] += 1

    def record_call(self, sku: str) -> None:
        """Count an adapter call, including cache and lock/semaphore waiters."""
        self._increment(sku, 'wrapper_calls')

    def record_request(self, sku: str) -> None:
        """Count immediately before the actual HTTP send, after acquiring capacity."""
        self._increment(sku, 'requests')

    def record_response(self, sku: str, status_code: int) -> None:
        """Count HTTP 200 responses independently of JSON or semantic validation."""
        if status_code == 200:
            self._increment(sku, 'responses_200')

    def record_error(self, sku: str) -> None:
        """Count failed HTTP/JSON responses or cancelled in-flight sends once."""
        self._increment(sku, 'errors')

    def record_cache_hit(self, sku: str) -> None:
        """Count successful request-local cache reuse, with no additional charge."""
        self._increment(sku, 'cache_hits')

    def snapshot(self) -> dict[str, Any]:
        """Return detached numeric statistics; estimates do not establish billing.

        Unknown SKU attempts make the total estimate incomplete. The total is the
        known priced subtotal; unknown entries retain a null unit/estimated price.
        """
        skus = {}
        attempted, successful = 0.0, 0.0
        complete = True
        for sku, counts in sorted(self._counts.items()):
            price = UNIT_PRICES_USD.get(sku)
            estimate = None if price is None else round(counts['requests'] * price, 6)
            success = None if price is None else round(counts['responses_200'] * price, 6)
            skus[sku] = {**counts, 'unit_price_usd': price, 'estimated_list_cost_usd': estimate, 'successful_list_cost_usd': success}
            if price is None and counts['requests']:
                complete = False
            attempted += estimate or 0
            successful += success or 0
        return {'pricing_date': PRICING_DATE, 'currency': 'USD', 'estimated_list_cost_usd': round(attempted, 6), 'successful_list_cost_usd': round(successful, 6), 'estimate_complete': complete, 'skus': skus}
