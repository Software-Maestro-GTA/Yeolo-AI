"""Resolve course venue IDs using only Google Places Text Search."""

import asyncio
import json
import logging
import re
import unicodedata
from dataclasses import dataclass, replace
from typing import Literal, Protocol, Self

import httpx
from pydantic import Field

from app.core.config import settings
from app.schemas.course import PlaceSchema
from app.schemas.course_anchors import AirportCandidate
from app.services.course_diversity import normalize_place_name
from app.services.course_meal_diagnostics import current_meal
from app.services.display_language import place_display_name
from app.services.maps_cost import MapsCostMetrics, classify_maps_sku
from app.services.place_categories import CANDIDATE_CATEGORIES

PLACE_SEARCH_URL = 'https://places.googleapis.com/v1/places:searchText'
PLACE_SEARCH_MASK = 'places.id'
MAX_SEARCH_IDS = 5
_PLACE_ID = re.compile(r'[A-Za-z0-9_-]+')
_CAFE_NAME = re.compile(r'\b(?:caf[eé]|coffee)\b|카페|커피|カフェ|コーヒー|珈琲|喫茶|咖啡', re.IGNORECASE)
logger = logging.getLogger(__name__)
type MatchKind = Literal['exact', 'overlap', 'local_only', 'display_only']
_MATCH_ORDER = ('exact', 'overlap', 'local_only', 'display_only')


class MapsProviderError(ValueError):
    """A sanitized provider error used for bounded recovery.

    Args:
        kind: Outage, authorization, invalid request, or unusable place data.
        status_code: Upstream HTTP status, when known.
        reason: Optional diagnostic code without raw query or provider data.
    """

    def __init__(
        self,
        kind: Literal['transient', 'unauthorized', 'invalid', 'not_found', 'place_data'],
        status_code: int | None = None,
        *,
        reason: str | None = None,
    ) -> None:
        self.kind = kind
        self.status_code = status_code
        self.reason = reason or kind
        super().__init__(f'Maps provider {kind} failure')

    @property
    def transient(self) -> bool:
        """Whether a bounded retry may recover this failure."""
        return self.kind == 'transient'


@dataclass(frozen=True)
class Destination:
    """Destination scope with a planned neighborhood hint for ordinary visits."""

    country_name: str
    city_name: str = ''
    search_region_name: str = ''
    neighborhood: str = ''


class InternalPlaceSchema(PlaceSchema):
    """Place ID with display and planning fields from the proposal."""

    category: str = Field(..., description='Proposed planning type, serialized as an app category')


@dataclass(frozen=True)
class VerifiedPlace:
    """Matched Maps ID and planning metadata for a named proposal."""

    place: PlaceSchema
    match_kind: MatchKind = 'exact'

    @property
    def match_rank(self) -> int:
        """Rank name agreement ahead of one-sided fallback matches."""
        return _MATCH_ORDER.index(self.match_kind)

    def for_candidate(self, candidate: _NamedPlace) -> Self:
        """Apply the selected proposal's label without changing the cached ID match."""
        label = place_display_name(candidate.name, candidate.display_name)
        if label == self.place.placeName:
            return self
        return replace(self, place=self.place.model_copy(update={'placeName': label}))


class _NamedPlace(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def display_name(self) -> str: ...


class _VisitProposal(_NamedPlace, Protocol):
    @property
    def category(self) -> str: ...

    @property
    def meal(self) -> str: ...


def _clean_query(value: str) -> str:
    return ' '.join(unicodedata.normalize('NFKC', value).split())


def meal_category_supported(category: str, meal: str) -> bool:
    """Check whether a visit code can fill the proposed meal slot.

    Args:
        category: Category proposed for an ordinary visit.
        meal: Breakfast, lunch, dinner or no meal.
    Returns:
        Whether the pair is allowed before searching for an ID. This does not
        establish a venue's menu or opening hours.
    """
    if meal == 'none':
        return category in CANDIDATE_CATEGORIES
    return category in {'FOOD', 'CAFE'} and meal in {'breakfast', 'lunch', 'dinner'}


def tourism_category_supported(category: str) -> bool:
    """Return whether a visit counts toward the required sightseeing stops."""
    return category in {'SPOT', 'CULTURE', 'NATURE', 'ACTIVITY'}


def _match_labels(
    local: tuple[str, ...], display: tuple[str, ...], *, allow_fallback: bool,
) -> tuple[str, MatchKind]:
    """Select a place ID using ranked local and display-name search results.

    Only mandatory meals can use one nonempty response or a unique leading
    result that is also among the other query's top three. A provider error
    never counts as an empty response.

    Raises:
        MapsProviderError: The searches failed to identify one eligible place.
    """
    if not local and not display:
        raise MapsProviderError('not_found', reason='both_names_not_found')
    if not local or not display:
        if allow_fallback:
            return (local[0], 'local_only') if local else (display[0], 'display_only')
        reason = 'display_name_not_found' if local else 'local_name_not_found'
        raise MapsProviderError('not_found', reason=reason)
    if local[0] == display[0]:
        return local[0], 'exact'
    if allow_fallback:
        local_lead = local[0] in display[:3]
        display_lead = display[0] in local[:3]
        if local_lead != display_lead:
            return (local[0] if local_lead else display[0]), 'overlap'
        if not set(local).isdisjoint(display):
            raise MapsProviderError('not_found', reason='ambiguous_match')
    raise MapsProviderError('not_found', reason='place_id_mismatch')


class VerifiedMapsProvider:
    """Resolve proposal IDs with a request-local asynchronous Places client.

    Args:
        client: Optional injected client, owned by the caller.
        api_key: Maps API key, defaulting to the configured key.
        concurrency: Maximum number of concurrent requests.
        language: Request language, validated before using Korean for local search.
    """

    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        api_key: str | None = None,
        concurrency: int = 6,
        language: str = 'ko',
    ) -> None:
        if not isinstance(language, str) or not re.fullmatch(r'[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*', language):
            raise ValueError('Invalid Maps language code')
        self.language = 'ko'
        self.client = client if client is not None else httpx.AsyncClient(timeout=httpx.Timeout(6))
        self.owns_client = client is None
        self.api_key = settings.GOOGLE_MAPS_API_KEY if api_key is None else api_key
        self.semaphore = asyncio.Semaphore(max(1, min(concurrency, 8)))
        self.cache: dict[str, tuple[str, ...]] = {}
        self.locks: dict[str, asyncio.Lock] = {}
        self.metrics = MapsCostMetrics()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        if self.owns_client:
            await self.client.aclose()

    async def _search_ids(
        self, query: str, *, language: str, included_type: str | None = None,
    ) -> tuple[str, ...]:
        """Send only the IDs field mask and retry a transient failure once."""
        body = {'textQuery': query, 'languageCode': language, 'pageSize': MAX_SEARCH_IDS}
        if included_type:
            body.update(includedType=included_type, strictTypeFiltering=True)
        headers = {'X-Goog-Api-Key': self.api_key, 'X-Goog-FieldMask': PLACE_SEARCH_MASK}
        options = {'headers': headers, 'json': body}
        sku = classify_maps_sku('POST', PLACE_SEARCH_URL, options)
        self.metrics.record_call(sku)
        key = json.dumps(body, sort_keys=True)
        async with self.locks.setdefault(key, asyncio.Lock()):
            if key in self.cache:
                self.metrics.record_cache_hit(sku)
                return self.cache[key]
            for attempt in range(2):
                sent = False
                try:
                    async with self.semaphore:
                        self.metrics.record_request(sku)
                        if (check := current_meal.get()) is not None:
                            check.maps_requests += 1
                        sent = True
                        response = await self.client.post(PLACE_SEARCH_URL, headers=headers, json=body)
                    self.metrics.record_response(sku, response.status_code)
                    identifiers = self._parse_ids(response)
                except asyncio.CancelledError:
                    if sent:
                        self.metrics.record_error(sku)
                    raise
                except httpx.TimeoutException:
                    failure = MapsProviderError('transient', reason='maps_timeout')
                except httpx.NetworkError:
                    failure = MapsProviderError('transient')
                except httpx.HTTPError:
                    failure = MapsProviderError('invalid')
                except MapsProviderError as error:
                    failure = error
                else:
                    if identifiers:
                        self.cache[key] = identifiers
                    return identifiers
                self.metrics.record_error(sku)
                if attempt or not failure.transient:
                    raise failure from None
                await asyncio.sleep(0.2)
        raise MapsProviderError('transient')

    @staticmethod
    def _parse_ids(response: httpx.Response) -> tuple[str, ...]:
        status = response.status_code
        if status in {401, 403}:
            raise MapsProviderError('unauthorized', status)
        if status == 429 or 500 <= status <= 599:
            raise MapsProviderError('transient', status)
        if status != 200:
            raise MapsProviderError('invalid', status)
        try:
            data = response.json()
        except (ValueError, UnicodeDecodeError):
            raise MapsProviderError('invalid', status) from None
        if not isinstance(data, dict) or 'error' in data:
            raise MapsProviderError('invalid', status)
        places = data.get('places', [])
        if not isinstance(places, list):
            raise MapsProviderError('invalid', status)
        ids = {}
        for place in places[:MAX_SEARCH_IDS]:
            identifier = place.get('id') if isinstance(place, dict) else None
            if not isinstance(identifier, str) or not _PLACE_ID.fullmatch(identifier):
                raise MapsProviderError('place_data', status)
            ids[identifier] = None
        return tuple(ids)

    async def resolve_destination(self, country: str, city: str) -> Destination:
        """Prepare the country and city names provided by BE for text search.

        Args:
            country: Destination country name supplied by BE.
            city: Destination city or region supplied by BE.

        Returns:
            Destination names with Unicode width and whitespace normalized.
        """
        return Destination(country_name=_clean_query(country), city_name=_clean_query(city))

    async def search(self, candidate: _VisitProposal, destination: Destination) -> VerifiedPlace:
        """Resolve a visit and keep the confidence of its meal match for selection.

        Args:
            candidate: Search name, display label and visit classification.
            destination: Destination context supplied for query disambiguation.

        Returns:
            Matched ID with the proposal's display and planning fields.

        Raises:
            ValueError: The category is unsuitable or the search name is empty.
            MapsProviderError: Missing or conflicting IDs, or a provider request failure.
        """
        if not meal_category_supported(candidate.category, candidate.meal):
            raise ValueError('Unsupported course visit category')
        included_type = None
        required_meal = candidate.meal in {'lunch', 'dinner'}
        if required_meal:
            included_type = 'restaurant' if candidate.category == 'FOOD' else 'cafe'
        elif candidate.category == 'CAFE':
            # The app category also includes bakeries and dessert shops.
            label = place_display_name(candidate.name, candidate.display_name)
            if _CAFE_NAME.search(_clean_query(f'{candidate.name} {label}')):
                included_type = 'cafe'
        return await self._search_place(
            candidate, destination, candidate.category,
            included_type=included_type, allow_fallback=required_meal,
        )

    async def search_lodging(self, candidate: _NamedPlace, destination: Destination) -> VerifiedPlace:
        """Resolve a named lodging ID in the destination search context."""
        if getattr(candidate, 'meal', 'none') != 'none':
            raise ValueError('Lodging cannot fill a meal slot')
        return await self._search_place(candidate, destination, 'lodging')

    async def _search_place(
        self, candidate: _NamedPlace, destination: Destination, category: str,
        *, included_type: str | None = None, allow_fallback: bool = False,
    ) -> VerifiedPlace:
        name = _clean_query(candidate.name)
        name_key = normalize_place_name(name)
        if not name_key:
            raise ValueError('Place name is blank')
        scope = (
            _clean_query(destination.neighborhood) if category != 'lodging' else '',
            _clean_query(destination.city_name),
            _clean_query(destination.search_region_name),
            _clean_query(destination.country_name),
        )

        def query(term: str) -> str:
            return ', '.join(part for part in (term, *scope) if part)

        label = _clean_query(place_display_name(name, candidate.display_name))
        if category in {'FOOD', 'CAFE'} and normalize_place_name(label) not in {'', name_key}:
            ids, display_ids = await self._lookup([
                (query(name), self.language), (query(label), self.language),
            ], included_type=included_type)
            identifier, match_kind = _match_labels(ids, display_ids, allow_fallback=allow_fallback)
            return self._matched_place(identifier, name, category, candidate.display_name, match_kind)
        ids = await self._search_ids(query(name), language=self.language, included_type=included_type)
        if not ids:
            raise MapsProviderError('not_found')
        return self._matched_place(ids[0], name, category, candidate.display_name)

    async def _lookup(
        self, queries: list[tuple[str, str]], *, included_type: str | None = None,
    ) -> list[tuple[str, ...]]:
        """Run related searches concurrently while retaining error categories."""
        tasks = [asyncio.create_task(self._search_ids(query, language=language, included_type=included_type))
                 for query, language in queries]
        try:
            results = await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        failures = []
        matches = []
        for result in results:
            if isinstance(result, MapsProviderError):
                failures.append(result)
            elif isinstance(result, BaseException):
                raise result
            else:
                matches.append(result)
        if failures:
            # Global request errors must surface even if the other name produced a bad ID.
            raise min(failures, key=lambda failure: (
                failure.kind not in {'unauthorized', 'invalid'}, failure.transient,
            ))
        return matches

    @staticmethod
    def _matched_place(
        identifier: str, name: str, category: str, display_name: str,
        match_kind: MatchKind = 'exact',
    ) -> VerifiedPlace:
        return VerifiedPlace(InternalPlaceSchema(
            placeId=identifier, placeName=place_display_name(name, display_name), category=category,
        ), match_kind=match_kind)

    async def search_airport_candidate(
        self, candidate: AirportCandidate, destination: Destination,
    ) -> VerifiedPlace | None:
        """Require the airport name and IATA searches to agree on the leading ID.

        Args:
            candidate: Airport search name, display label and IATA code.
            destination: Country and local context for disambiguation.
        Returns:
            The identified airport, or None if the searches disagree.
        Raises:
            MapsProviderError: A lookup could not be completed.
        """
        country = destination.country_name
        scope = ', '.join(part for value in (destination.city_name, destination.search_region_name, country)
                          if (part := _clean_query(value)))
        code = candidate.iata_code
        name = _clean_query(candidate.name)
        name_ids, code_ids = await self._lookup([
            (f'{name}, {scope}', self.language), (f'{code} airport, {country}', 'en'),
        ])
        if not code_ids:
            return None
        if name_ids and name_ids[0] == code_ids[0]:
            return self._matched_place(code_ids[0], name, 'airport', candidate.display_name)
        logger.info('Course airport ID did not match the airport name and code: iata=%s', code)
        return None
