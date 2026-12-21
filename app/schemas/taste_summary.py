"""Bounded UI copy and the public API-AI-1 summary contract."""

import unicodedata
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.taste_profile import TasteProfileSchema

SUMMARY_TYPE_COUNT = 3
ScaleLabel = Annotated[str, Field(min_length=1, max_length=2, pattern=r"^[가-힣]+$")]

# Four Korean characters per tag fit even when the model returns four tags.
GeneratedHashtag = Annotated[str, Field(
    min_length=2, max_length=5, pattern=r"^#[가-힣0-9_]{1,4}$",
    description="# 뒤에 공백 없는 한글·숫자·밑줄 1~4자만 작성. 영문·공백·문장부호 금지",
)]

SummaryTypeCode = Literal[
    "CAFE_DESSERT", "CULTURE", "BEACH", "OUTDOOR", "NATURE",
    "FOOD", "SHOPPING", "NIGHTLIFE", "WELLNESS", "EXPERIENCE", "HISTORY",
    "SIGHTSEEING", "PLACE_EXPLORATION", "AREA_DIVERSITY", "ACTIVITY_TIME", "DAY_NIGHT",
    "RECORD_PLACES", "RECORD_DAYS", "RECORD_PHOTOS",
]


class SummaryModel(BaseModel):
    """Reject extra output fields and blank/oversized strings in derived models."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class SummaryTypeCopy(SummaryModel):
    """One candidate chosen and named by the model, keyed to server evidence."""

    typeCode: SummaryTypeCode = Field(..., description="입력에 제공된 유형 코드")
    typeName: str = Field(..., min_length=1, max_length=24, description="장소 근거를 살려 직접 지은 짧은 한국어 여행 취향 이름")


class SummaryType(SummaryTypeCopy):
    """An observed interest, a visit distribution or a factual record."""

    lowName: ScaleLabel = Field(description="취향 막대 왼쪽 문구 (한글 최대 2자)")
    highName: ScaleLabel = Field(description="취향 막대 오른쪽 문구 (한글 최대 2자)")
    score: int = Field(..., strict=True, ge=0, le=100, description="보정 점수의 0~100 표시값, 확률 아님")


class CityRecommendation(SummaryModel):
    """One model-selected country/city pair; only output shape is validated."""

    countryName: str = Field(..., min_length=1, max_length=60, description="추천 국가명")
    cityName: str = Field(..., min_length=1, max_length=60, description="추천 도시명")
    reason: str = Field(..., min_length=1, max_length=60, description="취향과 도시 특징을 연결한 한 문장 추천 이유 (공백 포함 최대 60자)")


class SummaryCopy(SummaryModel):
    """Compact introduction and 3–4 unique tags shared by draft and response."""

    intro: str = Field(..., min_length=1, max_length=96, description="근거가 있는 여행 취향의 간단한 소개")
    hashtags: list[str] = Field(..., min_length=3, max_length=4, description="짧고 중복 없는 해시태그 3~4개")

    @field_validator("hashtags", mode="before")
    @classmethod
    def normalize_hashtag_prefixes(cls, values: Any) -> Any:
        """Preserve legacy prefix/Unicode normalization before item validation."""
        if not isinstance(values, list):
            return values
        return [
            "#" + unicodedata.normalize("NFKC", value).strip().removeprefix("#")
            if isinstance(value, str) else value for value in values
        ]

    @field_validator("hashtags")
    @classmethod
    def validate_hashtags(cls, values: list[str]) -> list[str]:
        """Normalize tags and enforce a conservative text-width budget.

        Actual pixel fitting remains the frontend's responsibility.
        Raises:
            ValueError: Tags are empty, duplicated, contain punctuation or exceed the budget.
        """
        tags = []
        widths = []
        for value in values:
            body = unicodedata.normalize("NFKC", value).strip().removeprefix("#")
            if not body or not all(char.isalnum() or char == "_" for char in body):
                raise ValueError("hashtags must contain only letters, numbers or underscores")
            tag = "#" + body
            width = sum(2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1 for char in tag)
            if width > 15:
                raise ValueError("hashtag exceeds the short-label budget")
            tags.append(tag)
            widths.append(width)
        if len({tag.casefold() for tag in tags}) != len(tags):
            raise ValueError("hashtags must be unique")
        if sum(widths) + 2 * (len(tags) - 1) > 48:
            raise ValueError("hashtags exceed the combined display budget")
        return tags


class TasteSummaryDraft(SummaryCopy):
    """Internal structured LLM output without editable scores or axis endpoints."""

    hashtags: list[GeneratedHashtag] = Field(
        ..., min_length=3, max_length=4,
        description="서로 다른 한국어 해시태그 3~4개. # 뒤 한글·숫자·밑줄 1~4자, 공백과 영문 금지",
        examples=[["#미식탐방", "#쇼핑투어", "#자연풍경"]],
    )
    types: list[SummaryTypeCopy] = Field(..., min_length=SUMMARY_TYPE_COUNT, max_length=SUMMARY_TYPE_COUNT, description="입력 후보에서 서로 다른 유형 세 개를 골라 표시 순서대로 작성")
    recommendCity: CityRecommendation = Field(..., description="취향에 맞게 직접 추천한 국가·도시·이유")


class TasteSummary(SummaryCopy):
    types: list[SummaryType] = Field(..., min_length=SUMMARY_TYPE_COUNT, max_length=SUMMARY_TYPE_COUNT, description="관심사와 방문 기록을 포함한 화면 항목 3개")
    recommendCity: CityRecommendation = Field(..., description="국가·도시·추천 이유")


class BehaviorAnalysisResponse(SummaryModel):
    """The complete SSE event data; internal evidence never enters this object."""

    tasteProfile: TasteProfileSchema = Field(..., description="기존 취향 점수")
    summary: TasteSummary = Field(..., description="화면에 표시할 취향 요약")
