"""Prepare grounded UI interests and assemble an LLM-selected city without map calls."""

from dataclasses import dataclass
from typing import Any

from app.schemas.taste_profile import AnalysisMetadataSchema, TasteProfileSchema
from app.schemas.taste_summary import (
    SUMMARY_TYPE_COUNT,
    CityRecommendation,
    SummaryType,
    TasteSummary,
    TasteSummaryDraft,
)
from app.services.behavior_statistics import UNKNOWN_PLACES

MIN_ANALYSIS_PHOTOS = 5


class InsufficientTasteEvidenceError(ValueError):
    """Signal a recoverable lack of evidence, mapped to API-AI-1 status 400."""

    def __init__(self) -> None:
        super().__init__('분석 가능한 사진을 최소 5장 추가해 주세요.')


# Never give two rows to a single group of related profile fields.
TYPE_DEFINITIONS = (
    ("CAFE_DESSERT", "foodPreference.cafeDessert", "카페·디저트", "food"),
    ("CULTURE", "activityPreference.viewing", "문화·예술 관람", "culture"),
    ("HISTORY", "preferredLocationType.historicalCity", "역사 탐방", "culture"),
    ("BEACH", "preferredLocationType.beachResort", "해변·휴양", "nature"),
    ("OUTDOOR", "activityPreference.adventure", "야외 활동", "activity"),
    ("NATURE", "travelPurpose.natureExploration", "자연 탐방", "nature"),
    ("FOOD", "travelPurpose.gourmet", "미식 탐방", "food"),
    ("SHOPPING", "activityPreference.shopping", "쇼핑", "shopping"),
    ("NIGHTLIFE", "activityPreference.nightlife", "밤문화", "nightlife"),
    ("WELLNESS", "travelPurpose.wellness", "휴식·웰니스", "wellness"),
    ("EXPERIENCE", "activityPreference.experience", "체험 활동", "activity"),
)


def _visit_patterns(stats: dict[str, Any]) -> list[dict[str, Any]]:
    """Describe the deduplicated sample only. Never write these ratios to the profile."""
    count = stats['visitCount']
    if count < 3:
        return []
    days = stats['distinctDayCount']
    patterns = []

    def add(code: str, name: str, low: str, high: str, ratio: float) -> None:
        patterns.append({
            'kind': 'pattern', 'typeCode': code, 'typeName': name,
            'lowName': low, 'highName': high, 'score': round(100 * ratio),
            'visitCount': count, 'distinctDayCount': days,
            'isProvisional': count < 6 or days < 3, 'isObserved': False,
        })

    add('PLACE_EXPLORATION', '방문 장소의 다양성', '재방문', '새 장소',
        (stats['distinctPlaceCount'] - 1) / (count - 1))
    distribution = stats['distributions']
    cities = distribution['city']
    if len(cities) > 1 and UNKNOWN_PLACES.isdisjoint(cities):
        add('AREA_DIVERSITY', '촬영 지역 분포', '집중', '분산',
            1 - sum((n / count) ** 2 for n in cities.values()))
    times = distribution['timeBucket']
    daytime = times.get('morning', 0) + times.get('afternoon', 0)
    # Do not represent night visits as afternoon or show two overlapping time axes.
    if daytime == count:
        add('ACTIVITY_TIME', '주간 촬영 시간', '오전', '오후', times.get('afternoon', 0) / count)
    else:
        add('DAY_NIGHT', '촬영 시간대', '낮', '밤', (count - daytime) / count)
    return sorted(patterns, key=lambda item: -abs(item['score'] - 50))


def _record_rows(stats: dict[str, Any]):
    """Keep three useful rows even when all photos belong to a single visit."""
    for code, name, number, unit in (
        ('RECORD_PLACES', '촬영 장소', stats['distinctPlaceCount'], '곳'),
        ('RECORD_DAYS', '촬영 일수', stats['distinctDayCount'], '일'),
        ('RECORD_PHOTOS', '분석한 사진', stats['validPhotoCount'], '장'),
    ):
        # Three or more visits already have a place diversity row.
        if code == 'RECORD_PLACES' and stats['visitCount'] >= 3:
            continue
        # Existing clients require a numeric value. Record rows have no preference meter.
        yield {
            'kind': 'record', 'typeCode': code, 'typeName': f'{name} · {number}{unit}',
            'lowName': '적음', 'highName': '많음', 'score': 50,
            'isProvisional': True, 'isObserved': False,
        }


def validate_taste_evidence(statistics: dict[str, Any]) -> None:
    """Require only five valid photos; dates and interest coverage are not gates.

    Args:
        statistics: Photo counts after duplicate IDs and unusable metadata are excluded.
    Raises:
        InsufficientTasteEvidenceError: Fewer than five usable photos remain.
    """
    if statistics['validPhotoCount'] < MIN_ANALYSIS_PHOTOS:
        raise InsufficientTasteEvidenceError


@dataclass(frozen=True)
class SummaryContext:
    """Request-scoped allowed facts; never contains raw photos or trace metadata."""

    types: list[dict[str, Any]]
    recommendation_interests: list[dict[str, Any]]

    def model_input(self) -> dict[str, Any]:
        """Return the minimum facts needed by the summary model."""
        return {
            "language": "ko",
            "hasSupportedPreferences": bool(self.recommendation_interests),
            "types": self.types,
            "recommendationInterests": self.recommendation_interests,
        }


def prepare_summary_context(profile: TasteProfileSchema, metadata: AnalysisMetadataSchema) -> SummaryContext:
    """Rank distinct interests, then use visit patterns and facts for remaining space.

    Args:
        profile: Final guarded profile, whose numeric values must remain unchanged.
        metadata: Internal visit evidence and deduplicated photo statistics.
    Returns:
        Three rows and the supporting interest evidence for the summary call.
        Only profile-backed interests are eligible for city recommendations.
    Raises:
        InsufficientTasteEvidenceError: Fewer than five usable photos remain.
    """
    validate_taste_evidence(metadata.statistics)
    ranked = []
    for order, (code, path, subject, group) in enumerate(TYPE_DEFINITIONS):
        evidence = metadata.fieldEvidence.get(path)
        section, key = path.split(".")
        score = getattr(getattr(profile, section), key)
        if evidence is None:
            continue
        days = evidence.evidence.get("distinctDayCount", 0)
        visits = evidence.evidence.get("visitCount", 0)
        if visits <= 0 or days <= 0:
            continue
        # Repetition governs score confidence, not eligibility for an observed UI axis.
        provisional = evidence.insufficientEvidence or path in metadata.fallbackFields or score < 4
        ranked.append(((-score, -days, -visits, order), group, {
            "kind": "interest", "typeName": f"{subject} · {visits}회",
            "lowName": "가끔", "highName": "자주",
            "matchedPlaceTypes": evidence.evidence.get("matchedPlaceTypes", []),
            "typeCode": code, "subject": subject, "sourceField": path,
            "sourceScore": score, "score": (score - 1) * 25,
            "visitCount": visits, "distinctDayCount": days,
            "confidence": evidence.confidence, "isProvisional": provisional, "isObserved": True,
        }))
    groups = set()
    interests = []
    for _, group, item in sorted(ranked):
        if group not in groups:
            interests.append(item)
            groups.add(group)

    patterns = _visit_patterns(metadata.statistics)
    # Prefer repeated interests. A well-supported pattern can displace a single
    # observation, but can never suppress an established profile preference.
    selected = [
        *(item for item in interests if item["confidence"] == "medium"),
        *(item for item in patterns if not item["isProvisional"]),
        *(item for item in interests if item["confidence"] == "low"),
        *(item for item in patterns if item["isProvisional"]),
        *_record_rows(metadata.statistics),
    ][:SUMMARY_TYPE_COUNT]

    recommendation_interests = [
        {key: item[key] for key in (
            "typeCode", "subject", "sourceScore", "visitCount",
            "distinctDayCount", "confidence", "isProvisional",
        )}
        for item in interests
    ]
    return SummaryContext(selected, recommendation_interests)


def assemble_taste_summary(draft: TasteSummaryDraft, context: SummaryContext) -> TasteSummary:
    """Validate generated type references and attach server-owned scores.

    Args:
        draft: Schema-validated copy and city recommendation; no editable scores or endpoints.
        context: Exact inputs used for that invocation.
    Returns:
        API-AI-1 summary in deterministic type order.
    Raises:
        ValueError: The model invents, duplicates or omits an axis.
    """
    codes = {item.typeCode for item in draft.types}
    if len(codes) != len(draft.types) or codes != {item["typeCode"] for item in context.types}:
        raise ValueError("Summary types must match the supported input types exactly")
    return TasteSummary(
        intro=draft.intro, hashtags=draft.hashtags,
        types=[SummaryType(
            typeCode=item["typeCode"], typeName=item["typeName"],
            lowName=item["lowName"], highName=item["highName"], score=item["score"],
        ) for item in context.types],
        recommendCity=CityRecommendation(
            countryName=draft.recommendCity.countryName, cityName=draft.recommendCity.cityName,
            reason=draft.recommendCity.reason,
        ),
    )
