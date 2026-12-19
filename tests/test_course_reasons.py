"""Check the preference evidence used by the visit-copy writer."""

import pytest

from app.agent.tools.verified_maps import InternalPlaceSchema
from app.schemas.course import DayItinerarySchema, StopSchema
from app.schemas.taste_profile import (
    ActivityPreferenceSchema,
    FoodPreferenceSchema,
    PreferredLocationTypeSchema,
    TasteProfileSchema,
    TravelPurposeSchema,
)
from app.services.course_reasons import preference_evidence


def profile_with_scores(**scores):
    payload = {
        key: dict.fromkeys(model.model_fields, 1)
        for key, model in {
            'travelPurpose': TravelPurposeSchema, 'activityPreference': ActivityPreferenceSchema,
            'foodPreference': FoodPreferenceSchema, 'preferredLocationType': PreferredLocationTypeSchema,
        }.items()
    }
    payload.update(travelPaceDensity='balanced', spendingTendency='moderate', companionType='friends')
    for path, value in scores.items():
        section, field = path.split('__')
        payload[section][field] = value
    return TasteProfileSchema.model_validate(payload)


def stop_with_type(category, index=1):
    return StopSchema.model_validate({
        'sequence': index, 'stayMinutes': 95, 'cost': 17000,
        'memo': '검증된 방문 메모', 'reason': '유명하고 조용한 숨은 명소이며 예약 없이 무료 입장 가능',
        'place': InternalPlaceSchema(placeId=f'verified-{index}', placeName=f'검증 장소 {index}',
                                     category=category),
    })


def content_day(*categories):
    return DayItinerarySchema(day=1, date='2026-10-05',
                              stops=[stop_with_type(category, index) for index, category in enumerate(categories, 1)])

@pytest.mark.parametrize('score', [1, 2, 3, 4, 5])
def test_only_explicit_high_compatible_scores_become_evidence(score):
    profile = profile_with_scores(travelPurpose__culturalExperience=score, travelPurpose__natureExploration=5)
    evidence = preference_evidence(profile, 'CULTURE')
    assert [(value, rule.label) for value, rule in evidence] == ([(score, '문화 체험')] if score >= 4 else [])
    assert preference_evidence(profile, 'unknown_provider_type') == []


@pytest.mark.parametrize('category', ['FOOD', 'restaurant', 'ramen_restaurant', 'sushi_restaurant'])
def test_food_types_share_gourmet_evidence_without_claiming_dietary_safety(category):
    profile = profile_with_scores(travelPurpose__gourmet=5, foodPreference__dietaryRestriction=5)
    assert [rule.label for _, rule in preference_evidence(profile, category)] == ['미식']


@pytest.mark.parametrize(('category', 'expected'), [
    ('SPOT', ['sightseeing']), ('CULTURE', ['viewing', 'sightseeing']),
    ('NATURE', ['natureExploration', 'sightseeing']), ('CAFE', ['cafeDessert']),
    ('NIGHTLIFE', ['nightlife']), ('ACTIVITY', ['activity']),
    ('LODGING', []), ('AIRPORT', []), ('unknown_provider_type', []),
])
def test_broad_categories_do_not_imply_specific_attractions_or_activities(category, expected):
    profile = profile_with_scores(
        travelPurpose__sightseeing=5, travelPurpose__natureExploration=4,
        travelPurpose__activity=4, travelPurpose__shopping=5, travelPurpose__wellness=5,
        activityPreference__viewing=5, activityPreference__nightlife=5,
        preferredLocationType__historicalCity=5, preferredLocationType__beachResort=5,
        preferredLocationType__themeParkResort=5, foodPreference__cafeDessert=4,
    )
    assert [rule.field for _, rule in preference_evidence(profile, category)] == expected
