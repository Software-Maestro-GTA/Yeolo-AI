"""Public request and compact SSE response contract for travel course generation."""

import re
from typing import Literal, Self
from uuid import UUID

from pydantic import (
    AliasChoices,
    BaseModel,
    Field,
    FieldSerializationInfo,
    field_serializer,
    field_validator,
    model_validator,
)

from app.schemas.taste_profile import TasteProfileSchema
from app.services.place_categories import (
    PLACE_CATEGORY_LABELS,
    PlaceCategoryCode,
    map_actual_place_category,
)


class TripConditionSchema(BaseModel):
    destinationCountry: str = Field(..., min_length=1, description="목적지 국가")
    destinationCity: str = Field(..., min_length=1, description="목적지 도시")
    startDate: str = Field(
        ..., pattern=r"^\d{4}-\d{2}-\d{2}$", description="시작일 (YYYY-MM-DD)"
    )
    totalDays: int = Field(..., ge=1, description="총 여행 일수")
    budget: float = Field(
        ...,
        strict=True,
        ge=0,
        allow_inf_nan=False,
        description="전체 여행 예상 예산 금액 (KRW), 초과해도 생성 허용",
    )


class CourseRequestSchema(BaseModel):
    userId: UUID = Field(..., description="사용자 ID (UUID)")
    language: str = Field(
        ..., description="호환용 BCP 47 언어 코드; 표시 문구는 한국어"
    )
    mbti: str | None = Field(None, description="사용자 MBTI")
    tasteProfile: TasteProfileSchema | None = Field(
        None, description="성향 프로필 데이터"
    )
    tripCondition: TripConditionSchema = Field(..., description="여행 제약 조건")

    @field_validator("language")
    @classmethod
    def normalize_language(cls, value: str) -> str:
        """Accept legacy locale notation and use Korean for all output."""
        value = value.strip().replace("_", "-")
        if not re.fullmatch(r"[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*", value):
            raise ValueError("language must be a BCP 47 language code")
        return "ko"

    @model_validator(mode="after")
    def check_mbti_or_taste_profile(self) -> Self:
        if not self.mbti and not self.tasteProfile:
            raise ValueError("mbti 또는 tasteProfile 중 최소 하나는 전달되어야 합니다.")
        return self


class PlaceSchema(BaseModel):
    """Map place identifier with proposed display name and itinerary category."""

    placeId: str = Field(
        ..., validation_alias=AliasChoices("placeId", "googlePlaceId"),
        description="검색으로 확보한 Google Maps Place ID",
    )
    placeName: str = Field(..., description="일정에 표시할 장소명. 후보의 display_name을 사용하고, 유효한 표시명이 없으면 검색명인 name을 사용합니다.")
    category: PlaceCategoryCode = Field(
        ...,
        description="앱 장소 분류: FOOD(맛집·미식), CAFE(카페·디저트), SPOT(스팟·명소), CULTURE(문화·전시), NATURE(자연·산책), ACTIVITY(액티비티·체험), NIGHTLIFE(야경·나이트), LODGING(숙소), AIRPORT(공항)",
        json_schema_extra={"enum": list(PLACE_CATEGORY_LABELS)},
    )

    @field_serializer("placeId")
    def serialize_place_id(self, value: str, info: FieldSerializationInfo) -> str:
        """Return the standalone public ID while preserving internal resource names.

        Args:
            value: Verified ID or internally normalized ``places/ID`` value.
            info: Serialization context identifying the public course response.
        Returns:
            Standalone ID for public responses, or the unchanged internal value.
        """
        if isinstance(info.context, dict) and info.context.get("public_response"):
            return value.removeprefix("places/")
        return value

    @field_serializer("category")
    def serialize_category(self, value: str, info: FieldSerializationInfo) -> str:
        """Map only explicit public output; keep raw types in internal dumps."""
        if isinstance(info.context, dict) and info.context.get("public_response"):
            return map_actual_place_category(value)
        return value


class StopSchema(BaseModel):
    sequence: int = Field(..., ge=1, description="방문 순서")
    stayMinutes: int = Field(..., ge=1, description="체류 시간 (분)")
    memo: str = Field(..., description="검증을 통과한 LLM 방문 팁; 생성·검증 미확보 시 빈 문자열")
    reason: str = Field(..., description="취향과 검증된 장소에 근거한 LLM 추천 이유; 생성·검증 미확보 시 빈 문자열")
    cost: int = Field(default=0, ge=0, description="예상 활동·식사·입장 비용, 해당 일차 숙박 또는 해당 방향 항공 비용 (KRW); 항공·숙박 추정액 미확보 시 0으로 표시하고 진행 메시지에서 안내함")
    place: PlaceSchema = Field(..., description="지도 연결용 장소 정보")


class DayItinerarySchema(BaseModel):
    day: int = Field(..., ge=1, description="일차")
    date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$", description="날짜")
    stops: list[StopSchema] = Field(..., description="일자별 방문 장소")


class ItinerarySchema(BaseModel):
    days: list[DayItinerarySchema] = Field(..., description="일자별 여정")


class CourseSchema(BaseModel):
    title: str = Field(..., description="한국어로 작성된 코스 제목")
    destinationCountry: str = Field(..., description="목적지 국가")
    destinationCity: str = Field(..., description="목적지 도시")
    startDate: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$", description="시작일")
    totalDays: int = Field(..., ge=1, description="총 여행 일수")
    totalCost: int = Field(
        default=0,
        ge=0,
        description="일정 비용과 확보한 왕복 교통·숙박 AI 추정액의 합계 (KRW); 공항·숙소 stop 비용은 중복 합산하지 않음",
    )
    tags: list[str] = Field(
        default_factory=list, description="한국어로 작성된 여행 태그"
    )
    itinerary: ItinerarySchema = Field(..., description="확정된 세부 여정")


class CourseResponseSchema(BaseModel):
    course: CourseSchema = Field(..., description="생성된 여행 코스")


class ProgressEventData(BaseModel):
    step: Literal["GENERATING_ROUTE"] = "GENERATING_ROUTE"
    message: str = Field(..., description="한국어로 작성된 진행 안내")
