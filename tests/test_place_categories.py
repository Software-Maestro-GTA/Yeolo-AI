"""Verify display groups without changing internal itinerary categories."""

import pytest
from pydantic import ValidationError

from app.agent.course_state import Candidate
from app.agent.tools.verified_maps import (
    InternalPlaceSchema,
    VerifiedPlace,
    meal_category_supported,
)
from app.schemas.course import CourseResponseSchema, PlaceSchema, StopSchema
from app.services.course_planning import _core_visit
from app.services.place_categories import (
    PLACE_CATEGORY_LABELS,
    map_actual_place_category,
)


@pytest.mark.parametrize(('actual', 'expected'), [
    ('restaurant', 'FOOD'), ('sushi_restaurant', 'FOOD'), ('market', 'FOOD'),
    ('coffee_shop', 'CAFE'), ('bakery', 'CAFE'), ('dessert_restaurant', 'CAFE'),
    ('observation_deck', 'SPOT'), ('tourist_attraction', 'SPOT'),
    ('museum', 'CULTURE'), ('historical_landmark', 'CULTURE'),
    ('park', 'NATURE'), ('hiking_area', 'NATURE'),
    ('theme_park', 'ACTIVITY'), ('spa', 'ACTIVITY'),
    ('pub', 'NIGHTLIFE'), ('night_club', 'NIGHTLIFE'),
    ('hotel', 'LODGING'), ('lodging', 'LODGING'), ('guest_house', 'LODGING'),
    ('airport', 'AIRPORT'), ('international_airport', 'AIRPORT'),
    ('unmapped_provider_type', 'SPOT'),
])
def test_actual_provider_types_map_to_requested_app_groups(actual, expected):
    assert map_actual_place_category(actual) == expected


@pytest.mark.parametrize('code', list(PLACE_CATEGORY_LABELS))
def test_public_codes_survive_validation_and_repeated_serialization(code):
    place = PlaceSchema(placeId='id', placeName='장소', category=code)
    wire = place.model_dump(by_alias=True, context={'public_response': True})
    assert wire['category'] == code
    assert PlaceSchema.model_validate(wire).model_dump(by_alias=True, context={'public_response': True}) == wire


@pytest.mark.parametrize('raw_type', ['museum', 'restaurant', 'hospital', 'UNKNOWN'])
def test_public_contract_rejects_raw_provider_types_and_unknown_codes(raw_type):
    with pytest.raises(ValidationError):
        PlaceSchema(placeId='id', placeName='장소', category=raw_type)


@pytest.mark.parametrize('category', ['museum', 'market', 'brunch_restaurant', 'dessert_restaurant', 'hospital', 'hotel', 'airport'])
def test_public_serialization_preserves_internal_meal_and_tourism_evidence(category):
    """Public FOOD/SPOT groups must never replace raw safety or copy inputs."""
    raw = InternalPlaceSchema(placeId='places/id', placeName='장소', category=category)
    venue = VerifiedPlace(raw)
    proposal = Candidate(name='장소', meal='none')
    before = raw.model_dump()
    meal_before = meal_category_supported(raw.category, 'dinner')
    core_before = _core_visit((proposal, venue))
    stop = StopSchema(sequence=1, stayMinutes=60, memo='방문 팁', reason='추천 이유',
                      place=raw)
    wire = stop.model_dump(by_alias=True, context={'public_response': True})
    assert wire['place']['placeId'] == 'id'
    assert wire['place']['category'] == map_actual_place_category(category)
    assert set(wire['place']) == {'placeId', 'placeName', 'category'}
    assert 'transportToNext' not in wire
    assert raw.category == stop.place.category == category
    assert raw.placeId == stop.place.placeId == 'places/id'
    assert raw.model_dump() == before
    assert InternalPlaceSchema.model_validate(before).category == category
    assert meal_category_supported(raw.category, 'dinner') == meal_before
    assert _core_visit((proposal, venue)) == core_before


@pytest.mark.parametrize('mode', ['validation', 'serialization'])
def test_public_response_schema_exposes_visit_groups_lodging_and_airport(mode):
    schema = CourseResponseSchema.model_json_schema(mode=mode)
    place = schema['$defs']['PlaceSchema']
    assert set(place['properties']) == set(place['required']) == {'placeId', 'placeName', 'category'}
    values = schema['$defs']['PlaceSchema']['properties']['category']['enum']
    assert values == ['FOOD', 'CAFE', 'SPOT', 'CULTURE', 'NATURE', 'ACTIVITY', 'NIGHTLIFE', 'LODGING', 'AIRPORT']
