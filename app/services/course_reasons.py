"""Select explicit preference evidence without generating display copy."""

from dataclasses import dataclass

from app.schemas.taste_profile import TasteProfileSchema
from app.services.place_categories import map_actual_place_category

# Only explicit legacy types support narrower claims such as a beach or a spa.
LEGACY_CULTURE = frozenset({'museum', 'art_gallery', 'cultural_center', 'historical_landmark', 'historical_place', 'monument', 'heritage_museum', 'history_museum', 'buddhist_temple', 'shinto_shrine', 'hindu_temple', 'mosque', 'church', 'synagogue'})
CULTURE = LEGACY_CULTURE | {'CULTURE'}
NATURE = frozenset({'NATURE', 'park', 'national_park', 'state_park', 'nature_preserve', 'botanical_garden', 'garden', 'hiking_area', 'beach', 'wildlife_park'})
VIEWING = CULTURE | frozenset({'aquarium', 'zoo', 'planetarium', 'observation_deck', 'botanical_garden'})
CAFE = frozenset({'CAFE', 'cafe', 'coffee_shop', 'tea_house', 'bakery', 'dessert_shop', 'dessert_restaurant', 'ice_cream_shop', 'chocolate_shop', 'pastry_shop'})
SHOPPING = frozenset({'shopping_mall', 'department_store', 'shopping_center', 'clothing_store', 'book_store', 'gift_shop', 'souvenir_store', 'market'})
WELLNESS = frozenset({'spa', 'wellness_center', 'massage', 'sauna', 'yoga_studio'})
NIGHTLIFE = frozenset({'NIGHTLIFE', 'night_club', 'bar', 'pub', 'wine_bar', 'dance_club'})


@dataclass(frozen=True)
class PreferenceRule:
    """An explicit profile score and a conservative set of compatible place types."""

    section: str
    field: str
    label: str
    categories: frozenset[str]


RULES = (
    PreferenceRule('travelPurpose', 'culturalExperience', '문화 체험', CULTURE),
    PreferenceRule('activityPreference', 'viewing', '관람', VIEWING),
    PreferenceRule('foodPreference', 'cafeDessert', '카페·디저트', CAFE),
    PreferenceRule('travelPurpose', 'natureExploration', '자연 탐방', NATURE),
    PreferenceRule('travelPurpose', 'gourmet', '미식', frozenset({'FOOD'})),
    PreferenceRule('activityPreference', 'gourmetExploration', '미식 탐방', frozenset({'FOOD'})),
    PreferenceRule('travelPurpose', 'activity', '액티비티', frozenset({'ACTIVITY'})),
    PreferenceRule('activityPreference', 'experience', '체험', frozenset({'ACTIVITY'})),
    PreferenceRule('travelPurpose', 'shopping', '쇼핑', SHOPPING),
    PreferenceRule('activityPreference', 'shopping', '쇼핑', SHOPPING),
    PreferenceRule('travelPurpose', 'relaxation', '휴식', NATURE | CAFE | WELLNESS),
    PreferenceRule('activityPreference', 'relaxation', '휴식', NATURE | CAFE | WELLNESS),
    PreferenceRule('travelPurpose', 'wellness', '웰니스', WELLNESS),
    PreferenceRule('activityPreference', 'nightlife', '밤문화', NIGHTLIFE),
    PreferenceRule('travelPurpose', 'sightseeing', '관광', VIEWING | NATURE | frozenset({'SPOT', 'tourist_attraction'})),
    PreferenceRule('travelPurpose', 'selfDevelopment', '배움', LEGACY_CULTURE | {'library'}),
    PreferenceRule('preferredLocationType', 'beachResort', '해변 방문', frozenset({'beach'})),
    PreferenceRule('preferredLocationType', 'historicalCity', '역사 공간 방문', frozenset({'historical_landmark', 'historical_place', 'monument', 'heritage_museum', 'history_museum'})),
    PreferenceRule('preferredLocationType', 'themeParkResort', '테마파크 방문', frozenset({'amusement_park', 'theme_park', 'water_park'})),
)


def preference_evidence(profile: TasteProfileSchema, category: str) -> list[tuple[int, PreferenceRule]]:
    """Select explicit high preferences compatible with the itinerary category.

    Args:
        profile: Supplied user preference scores.
        category: Itinerary place category carried by the matched proposal.
    Returns:
        Matching scores and rules with scores at least four; no display prose.
    """
    if category not in {'market', 'breakfast_restaurant'} and map_actual_place_category(category) == 'FOOD':
        category = 'FOOD'
    matches = []
    for rule in RULES:
        score = getattr(getattr(profile, rule.section), rule.field)
        if score >= 4 and category in rule.categories:
            matches.append((score, rule))
    return matches
