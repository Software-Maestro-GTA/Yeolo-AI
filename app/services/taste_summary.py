"""Prepare grounded UI interests and assemble an LLM-selected city without map calls."""

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from app.schemas.taste_profile import AnalysisMetadataSchema, TasteProfileSchema
from app.schemas.taste_summary import (
    SUMMARY_TYPE_COUNT,
    CityRecommendation,
    SummaryType,
    TasteSummary,
    TasteSummaryDraft,
)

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
    ("SIGHTSEEING", "travelPurpose.sightseeing", "명소 탐방", "sights"),
    ("BEACH", "preferredLocationType.beachResort", "해변·휴양", "nature"),
    ("OUTDOOR", "activityPreference.adventure", "야외 활동", "activity"),
    ("NATURE", "travelPurpose.natureExploration", "자연 탐방", "nature"),
    ("FOOD", "travelPurpose.gourmet", "미식 탐방", "food"),
    ("SHOPPING", "activityPreference.shopping", "쇼핑", "shopping"),
    ("NIGHTLIFE", "activityPreference.nightlife", "밤문화", "nightlife"),
    ("WELLNESS", "travelPurpose.wellness", "휴식·웰니스", "wellness"),
    ("EXPERIENCE", "activityPreference.experience", "체험 활동", "activity"),
)


def _fallback_rows(stats: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Fill only missing slots, without converting time or city distributions into preferences."""
    count = stats["visitCount"]
    if count >= 3:
        score = round(100 * (stats["distinctPlaceCount"] - 1) / (count - 1))
        yield {
            "kind": "pattern", "typeCode": "PLACE_EXPLORATION",
            "typeName": "여행지를 고르는 방식",
            "lowName": "익숙한 곳", "highName": "새로운 곳", "score": score,
            "visitCount": count, "distinctDayCount": stats["distinctDayCount"],
            "isProvisional": True, "isObserved": False,
        }
    for code, name, number, unit in (
        ('RECORD_PLACES', '사진에 담은 곳', stats['distinctPlaceCount'], '곳'),
        ('RECORD_DAYS', '여행을 담은 날', stats['distinctDayCount'], '일'),
        ('RECORD_PHOTOS', '여행 사진', stats['validPhotoCount'], '장'),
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
    places: list[dict[str, Any]] = field(default_factory=list)

    def model_input(self) -> dict[str, Any]:
        """Return the minimum facts needed by the summary model."""
        return {
            "language": "ko",
            "hasSupportedPreferences": bool(self.recommendation_interests),
            "types": self.types,
            "places": self.places,
            "recommendationInterests": self.recommendation_interests,
        }


def prepare_summary_context(
    profile: TasteProfileSchema, metadata: AnalysisMetadataSchema,
    places: list[dict[str, Any]] | None = None,
) -> SummaryContext:
    """Rank distinct interests, then use visit patterns and facts for remaining space.

    Args:
        profile: Final guarded profile, whose numeric values must remain unchanged.
        metadata: Internal visit evidence and deduplicated photo statistics.
        places: Anonymized details about the facilities in this request.
    Returns:
        All qualifying interests with enough fallback rows to fill the screen.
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
        # Museums and historic sites already have their own more specific axes.
        if code == "SIGHTSEEING" and "tourist_attraction" not in evidence.evidence.get("matchedPlaceTypes", []):
            continue
        # Repetition governs score confidence, not eligibility for an observed UI axis.
        provisional = evidence.insufficientEvidence or path in metadata.fallbackFields or score < 4
        ranked.append(((-score, -days, -visits, order), group, {
            "kind": "interest",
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

    if places:
        # A museum or park may also be tagged as a tourist attraction. Only
        # offer a separate sightseeing row when it contributes a distinct venue.
        specific = {tag for item in interests if item["typeCode"] != "SIGHTSEEING"
                    for tag in item["matchedPlaceTypes"]}
        if not any("tourist_attraction" in place["types"] and specific.isdisjoint(place["types"])
                   for place in places):
            interests = [item for item in interests if item["typeCode"] != "SIGHTSEEING"]

    # Let the model choose among all supported interests. Never let a generic
    # distribution replace a concrete venue when three interests are available.
    candidates = list(interests)
    for fallback in _fallback_rows(metadata.statistics):
        if len(candidates) >= SUMMARY_TYPE_COUNT:
            break
        candidates.append(fallback)

    recommendation_interests = [
        {key: item[key] for key in (
            "typeCode", "subject", "sourceScore", "visitCount",
            "distinctDayCount", "confidence", "isProvisional",
        )}
        for item in interests
    ]
    return SummaryContext(candidates, recommendation_interests, places or [])


# Reject obvious cross-category labels while leaving the wording to the model.
_TOPIC_WORDS = {
    "CAFE_DESSERT": ("카페", "디저트", "커피", "빵집", "베이커리", "로스터리"),
    "CULTURE": ("미술관", "전시", "박물관", "공연", "갤러리"),
    "SHOPPING": ("쇼핑", "백화점", "편집숍", "상점"),
    "NATURE": ("공원", "숲길", "자연", "정원"),
    "NIGHTLIFE": ("밤문화", "클럽", "술집"),
    "BEACH": ("해변", "해수욕장", "바닷가"),
    "HISTORY": ("역사", "궁궐", "유적"),
    "FOOD": ("맛집", "미식", "식당", "먹거리"),
    "WELLNESS": ("스파", "요가", "웰니스"),
    "OUTDOOR": ("등산", "트레킹", "스키"),
    "EXPERIENCE": ("체험", "공방", "놀이공원"),
    "SIGHTSEEING": ("명소", "랜드마크", "전망대"),
}
_UNSUPPORTED = re.compile(
    r"미확인|촬영|분포|다양성|통계|성격|소비|명품|사치|가성비|럭셔리|내향|외향|혼행|동행|계획형|즉흥형|아침형|야행성"
)


def _display_name(item: dict[str, Any], proposed: str, used: set[str]) -> str:
    """Keep creative labels, falling back locally for misleading or duplicate titles."""
    if item["kind"] == "record":
        return item["typeName"]
    fallback = item.get("subject") or item["typeName"]
    title = " ".join(proposed.split())
    compact = title.replace(" ", "")
    if (not re.fullmatch(r"[가-힣 ·]+", title) or not re.search("[가-힣]", title)
            or compact in used or _UNSUPPORTED.search(compact)):
        return fallback
    if item["isProvisional"] and re.search("마니아|매니아|애호가|단골|매일|항상|무조건|최애", compact):
        return fallback
    topics = {code for code, terms in _TOPIC_WORDS.items() if any(word in compact for word in terms)}
    if topics and item["typeCode"] not in topics:
        return fallback
    return title


def assemble_taste_summary(draft: TasteSummaryDraft, context: SummaryContext) -> TasteSummary:
    """Validate generated type references and attach server-owned scores.

    Args:
        draft: Schema-validated copy and city recommendation; no editable scores or endpoints.
        context: Exact inputs used for that invocation.
    Returns:
        API-AI-1 summary in the selected order, with scores looked up by code.
    Raises:
        ValueError: The model invents, duplicates or omits an axis.
    """
    candidates = {item["typeCode"]: item for item in context.types}
    codes = {row.typeCode for row in draft.types}
    if len(codes) != SUMMARY_TYPE_COUNT or not codes.issubset(candidates):
        raise ValueError("Select three distinct types supported by visit evidence")
    rows = []
    used: set[str] = set()
    for row in draft.types:
        item = candidates[row.typeCode]
        name = _display_name(item, row.typeName, used)
        used.add(name.replace(" ", ""))
        rows.append(SummaryType(
            typeCode=row.typeCode, typeName=name, lowName=item["lowName"],
            highName=item["highName"], score=item["score"],
        ))
    return TasteSummary(
        intro=draft.intro, hashtags=draft.hashtags, types=rows,
        recommendCity=CityRecommendation(
            countryName=draft.recommendCity.countryName, cityName=draft.recommendCity.cityName,
            reason=draft.recommendCity.reason,
        ),
    )
