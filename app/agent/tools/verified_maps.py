"""Resolve course venue IDs using only Google Places Text Search."""

import asyncio
import json
import logging
import re
import unicodedata
from dataclasses import dataclass
from typing import Literal, Protocol, Self

import httpx
from pydantic import Field

from app.core.config import settings
from app.schemas.course import PlaceSchema
from app.schemas.course_anchors import AirportCandidate
from app.services.course_diversity import normalize_place_name
from app.services.display_language import is_korean_text
from app.services.maps_cost import MapsCostMetrics, classify_maps_sku

PLACE_SEARCH_URL = 'https://places.googleapis.com/v1/places:searchText'
PLACE_SEARCH_MASK = 'places.id'
MAX_SEARCH_IDS = 5
_PLACE_ID = re.compile(r'[A-Za-z0-9_-]+')
logger = logging.getLogger(__name__)


class MapsProviderError(ValueError):
    """A sanitized provider error used for bounded recovery.

    Args:
        kind: Outage, authorization, invalid request, or unusable place data.
        status_code: Upstream HTTP status, when known.
    """

    def __init__(
        self,
        kind: Literal['transient', 'unauthorized', 'invalid', 'not_found', 'place_data'],
        status_code: int | None = None,
    ) -> None:
        self.kind = kind
        self.status_code = status_code
        super().__init__(f'Maps provider {kind} failure')

    @property
    def transient(self) -> bool:
        """Whether a bounded retry may recover this failure."""
        return self.kind == 'transient'


@dataclass(frozen=True)
class Destination:
    """BE destination names and optional regional search context."""

    country_name: str
    city_name: str = ''
    search_region_name: str = ''


class InternalPlaceSchema(PlaceSchema):
    """Place ID with display and planning fields from the proposal."""

    category: str = Field(..., description='Proposed planning type, serialized as an app category')


@dataclass(frozen=True)
class VerifiedPlace:
    """Matched Maps ID and planning metadata for a named proposal."""

    place: PlaceSchema


class _NamedPlace(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def english_name(self) -> str: ...

    @property
    def display_name(self) -> str: ...


class _VisitProposal(_NamedPlace, Protocol):
    @property
    def category(self) -> str: ...

    @property
    def meal(self) -> str: ...


def _clean_query(value: str) -> str:
    return ' '.join(unicodedata.normalize('NFKC', value).split())


def _geographic_area(types: list[str]) -> bool:
    """Reject area centroids and address/road records as individual visit venues."""
    excluded = {'neighborhood', 'locality', 'postal_town', 'colloquial_area', 'country', 'continent', 'political', 'route', 'intersection', 'geocode', 'street_address', 'plus_code'}
    return any(kind in excluded or kind.startswith(('sublocality', 'administrative_area', 'postal_code')) for kind in types)


def meal_category_supported(category: str, meal: str) -> bool:
    """Require a concrete meal-serving business, consistently across all stages.

    A market, generic food tag, or dessert venue does not establish lunch/dinner
    service. Restricted meal categories cannot be promoted by generic food tags.
    """
    if meal == 'none':
        return True
    if category == 'breakfast_restaurant':
        return meal == 'breakfast'
    if category == 'dessert_restaurant':
        return False
    if category == 'brunch_restaurant':
        return meal in {'breakfast', 'lunch'}
    if category in {'restaurant', 'food_court', 'meal_takeaway', 'noodle_shop', 'sandwich_shop'} or category.endswith('_restaurant'):
        return True
    return meal == 'breakfast' and category in {'cafe', 'coffee_shop', 'bakery'}


def _transit_node(types: list[str]) -> bool:
    """A transport access point cannot stand in for a similarly named attraction."""
    excluded = {'bus_stop', 'bus_station', 'train_station', 'subway_station', 'transit_station', 'light_rail_station', 'transit_depot', 'ferry_terminal', 'taxi_stand', 'airport', 'international_airport', 'regional_airport', 'heliport'}
    return any(kind in excluded for kind in types)


def individual_place_category_supported(category: str) -> bool:
    """Reject geographic records and transport access points at adapter boundaries."""
    return not (_geographic_area([category]) or _transit_node([category]))


TOURISM_CATEGORIES = frozenset({
    'museum', 'art_gallery', 'cultural_center', 'historical_landmark', 'historical_place', 'monument',
    'heritage_museum', 'history_museum', 'buddhist_temple', 'shinto_shrine', 'hindu_temple', 'mosque',
    'church', 'synagogue', 'library', 'park', 'national_park', 'state_park', 'nature_preserve',
    'botanical_garden', 'garden', 'hiking_area', 'beach', 'wildlife_park', 'aquarium', 'zoo',
    'planetarium', 'observation_deck', 'tourist_attraction', 'amusement_park', 'theme_park', 'water_park',
    'shopping_mall', 'department_store', 'shopping_center', 'clothing_store', 'book_store',
    'gift_shop', 'souvenir_store', 'market', 'spa', 'wellness_center', 'massage', 'sauna', 'yoga_studio',
    'night_club', 'bar', 'pub', 'wine_bar', 'dance_club', 'convention_center',
    'sports_complex', 'stadium', 'bowling_alley', 'golf_course', 'ski_resort',
    'performing_arts_theater', 'movie_theater',
})


def tourism_category_supported(category: str) -> bool:
    """Admit concrete provider categories that can serve as sightseeing visits."""
    return category in TOURISM_CATEGORIES


def individual_travel_category_supported(category: str) -> bool:
    """Require an actual sightseeing, meal or refreshment venue category.

    Args:
        category: Concrete type selected from an Essentials provider response.

    Returns:
        Whether the supplied category supports a course visit. Generic tags and
        unrelated businesses cannot consume a named candidate's first search hit.
    """
    refreshment_categories = {
        'cafe', 'coffee_shop', 'tea_house', 'bakery', 'dessert_shop',
        'dessert_restaurant', 'ice_cream_shop', 'chocolate_shop', 'pastry_shop',
    }
    return (
        tourism_category_supported(category)
        or meal_category_supported(category, 'breakfast')
        or meal_category_supported(category, 'lunch')
        or category in refreshment_categories
    )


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

    async def _search_ids(self, query: str, *, language: str) -> tuple[str, ...]:
        """Send only the IDs field mask and retry a transient failure once."""
        body = {'textQuery': query, 'languageCode': language, 'pageSize': MAX_SEARCH_IDS}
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
                        sent = True
                        response = await self.client.post(PLACE_SEARCH_URL, headers=headers, json=body)
                    self.metrics.record_response(sku, response.status_code)
                    identifiers = self._parse_ids(response)
                except asyncio.CancelledError:
                    if sent:
                        self.metrics.record_error(sku)
                    raise
                except (httpx.TimeoutException, httpx.NetworkError):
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
        """Resolve the leading ID for a venue proposal scoped to the destination.

        Args:
            candidate: Proposed name, optional alias, and visit classification.
            destination: Destination context supplied for query disambiguation.

        Returns:
            Matched ID with the proposal's display and planning fields.

        Raises:
            ValueError: Candidate category is unsuitable or names do not match.
            MapsProviderError: Provider outage, authorization or response failure.
        """
        category = _clean_query(candidate.category).lower().replace(' ', '_')
        if category == 'attraction':
            category = 'tourist_attraction'
        if not individual_travel_category_supported(category) or not meal_category_supported(category, candidate.meal):
            raise ValueError('Unsupported course visit category')
        return await self._search_place(candidate, destination, category)

    async def search_lodging(self, candidate: _NamedPlace, destination: Destination) -> VerifiedPlace:
        """Resolve a named lodging ID in the destination search context."""
        if getattr(candidate, 'meal', 'none') != 'none':
            raise ValueError('Lodging cannot fill a meal slot')
        return await self._search_place(candidate, destination, 'lodging')

    async def _search_place(
        self, candidate: _NamedPlace, destination: Destination, category: str,
    ) -> VerifiedPlace:
        name = _clean_query(candidate.name)
        if not normalize_place_name(name):
            raise ValueError('Place name is blank')
        country = destination.country_name
        context = (
            _clean_query(destination.city_name),
            _clean_query(destination.search_region_name),
            _clean_query(country),
        )
        alias = _clean_query(candidate.english_name)
        names = [(name, self.language)]
        if alias and normalize_place_name(alias) != normalize_place_name(name):
            names.append((alias, 'en'))
        queries = [(', '.join(part for part in (label, *context) if part), language)
                   for label, language in names]
        results = await self._lookup(queries)
        if not results[0] or any(not ids or ids[0] != results[0][0] for ids in results[1:]):
            raise ValueError('Place names do not resolve to the same leading Google Maps ID')
        return self._matched_place(results[0][0], name, category, candidate.display_name)

    async def _lookup(self, queries: list[tuple[str, str]]) -> list[tuple[str, ...]]:
        """Run related searches concurrently while retaining error categories."""
        tasks = [asyncio.create_task(self._search_ids(query, language=language))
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
            raise min(failures, key=lambda failure: failure.transient)
        return matches

    @staticmethod
    def _matched_place(
        identifier: str, name: str, category: str, display_name: str,
    ) -> VerifiedPlace:
        label = _clean_query(display_name)
        if len(label) > 160 or not is_korean_text(label):
            label = name
        return VerifiedPlace(InternalPlaceSchema(
            placeId=identifier, placeName=label, category=category,
        ))

    async def search_airport_candidate(
        self, candidate: AirportCandidate, destination: Destination,
    ) -> VerifiedPlace | None:
        """Match a proposed name or alias to its leading IATA search result.

        Args:
            candidate: Proposed airport names and IATA code.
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
        alias = _clean_query(candidate.english_name)
        name_ids, code_ids = await self._lookup([
            (f'{name}, {scope}', self.language), (f'{code} airport, {country}', 'en'),
        ])
        if not code_ids:
            return None
        if name_ids and name_ids[0] == code_ids[0]:
            return self._matched_place(code_ids[0], name, 'airport', candidate.display_name)
        if alias and normalize_place_name(alias) != normalize_place_name(name):
            alias_ids = await self._search_ids(f'{alias}, {scope}', language='en')
            if alias_ids and alias_ids[0] == code_ids[0]:
                return self._matched_place(code_ids[0], alias, 'airport', candidate.display_name)
        logger.info('Course airport ID did not match the airport name and code: iata=%s', code)
        return None
