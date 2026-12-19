"""Build a shared city and neighborhood plan before proposing daily stops."""

import asyncio
import json
import logging
from contextlib import AsyncExitStack
from typing import Annotated, Literal

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.agent.tools.verified_maps import Destination
from app.core.config import settings
from app.core.llm import get_abto
from app.schemas.course import CourseRequestSchema
from app.services.course_diversity import normalize_place_name

logger = logging.getLogger(__name__)
MAX_RECENT_AREAS = 5
_PLANNING_TIMEOUT_SECONDS = 10.0
# Leave time to start a normal daily draft and finalize its verified results.
_DRAFT_RESERVE_SECONDS = 12.0
_MIN_PLANNING_SECONDS = 2.0

_AREA_PROMPT = ChatPromptTemplate.from_messages([
    ('system', '''여행 일수만큼 날짜순으로 각 날짜의 거점 도시(base_city)와 실제 방문 동네(neighborhood)를 계획하세요.
    목적지가 도시라면 scope를 city로 정하고 모든 날짜에 요청 도시를 거점으로 사용하세요. 주나 도처럼 여러 도시를 포함하는 광역 목적지가 명확할 때만 scope를 region으로 정하고, 그 안에 있는 실제 도시를 거점으로 선택하세요. 같은 거점 도시의 일정은 연달아 배치하세요.
    하루에 명소·식당을 가까이에서 찾을 수 있는 실제 동네나 인접한 생활권을 선택하세요. 한국어 통용명이 있으면 우선하고, 없으면 현지 이름을 유지하세요.
    첫날과 마지막 날에는 여행지 진입·출발을 고려하고, 인접한 동네를 연이어 배치해 불필요한 왕복과 숙소 이동을 줄이세요.
    취향과 계절에 맞는 방문지가 많은 동네를 고르세요. 비슷한 선택지 중에는 최근 추천한 동네(recent_areas)와 다른 곳을 우선하세요. 일정에 맞으면 한 동네를 여러 날 사용해도 됩니다.
    목적지 밖의 도시나 임의의 방위 구획을 만들지 마세요. 개별 장소, 주소, 좌표, 장소 ID, 이동 시간, 비용은 작성하지 마세요.'''),
    ('human', '{context}'),
])


class DayAreaPlan(BaseModel):
    """Store the stable city and local visit area for one itinerary day."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    base_city: str = Field(min_length=1, description='City anchoring this itinerary day')
    neighborhood: str = Field(default='', max_length=60, description='Local visit area, if known')

    @property
    def label(self) -> str:
        """Return the shared city and neighborhood prompt label."""
        if self.neighborhood:
            return f'{self.base_city} / {self.neighborhood}'
        return self.base_city


_AreaLabel = Annotated[str, StringConstraints(
    strip_whitespace=True, min_length=1, max_length=60, pattern=r'^[^/:<>\r\n]+$',
)]


class _AreaDraftDay(BaseModel):
    base_city: _AreaLabel = Field(description='Actual city that serves as the base for this day')
    neighborhood: _AreaLabel = Field(description='Actual neighborhood or compact visitor area in the base city')


class _AreaDraft(BaseModel):
    scope: Literal['city', 'region'] = Field(description='Whether the destination is a city or a broader region')
    days: list[_AreaDraftDay] = Field(min_length=1, description='One base city and visit area per day, in date order')


async def plan_course_areas(
    request: CourseRequestSchema,
    destination: Destination,
    *,
    recent_areas: list[str],
    deadline: float | None = None,
) -> tuple[DayAreaPlan, ...]:
    """Plan every date with one bounded Gemini request.

    Args:
        request: Travel duration, season, and preferences.
        destination: Normalized destination used for the fallback city.
        recent_areas: Area labels from recent itinerary history.
        deadline: Optional absolute deadline on the current event loop.
    Returns:
        One immutable entry per date. Optional planning failures use the
        destination city for every date and keep the daily draft available.
    Raises:
        asyncio.CancelledError: The caller cancelled planning during model I/O.
    """
    trip = request.tripCondition
    city = destination.city_name or trip.destinationCity
    fallback = (DayAreaPlan(base_city=city),) * trip.totalDays
    remaining = _PLANNING_TIMEOUT_SECONDS
    if deadline is not None:
        remaining = min(remaining, deadline - asyncio.get_running_loop().time() - _DRAFT_RESERVE_SECONDS)
    if remaining < _MIN_PLANNING_SECONDS:
        return fallback

    context = json.dumps({
        'destination': city,
        'country': destination.country_name or trip.destinationCountry,
        'start_date': trip.startDate,
        'total_days': trip.totalDays,
        'preferences': request.tasteProfile.model_dump(mode='json') if request.tasteProfile is not None else request.mbti,
        'recent_areas': recent_areas[:MAX_RECENT_AREAS],
    }, ensure_ascii=False)
    try:
        async with asyncio.timeout(remaining), AsyncExitStack() as clients:
            abto = get_abto()
            sync_options = abto.openai_options()
            clients.enter_context(sync_options['http_client'])
            async_options = abto.async_openai_options()
            await clients.enter_async_context(async_options['http_client'])
            model = ChatOpenAI(
                model=settings.COURSE_GEMINI_MODEL_NAME,
                use_responses_api=False,
                temperature=None,
                reasoning_effort=settings.GEMINI_THINKING_LEVEL,
                timeout=remaining,
                max_retries=0,
                max_tokens=800,
                **sync_options,
                http_async_client=async_options['http_client'],
            )
            chain = _AREA_PROMPT | model.with_structured_output(
                _AreaDraft, method='json_schema', strict=False,
            )
            with abto.with_context(feature_id='course.candidates.generate', device_id=str(request.userId)):
                draft = await chain.ainvoke({'context': context})
        if len(draft.days) != trip.totalDays or any(
            not any(char.isalpha() for char in label)
            for day in draft.days
            for label in (day.base_city, day.neighborhood)
        ):
            logger.info('Course neighborhood plan unavailable: incomplete or invalid daily labels')
            return fallback
        if draft.scope == 'region':
            destination_key = normalize_place_name(city)
            if any(normalize_place_name(day.base_city) == destination_key for day in draft.days):
                logger.info('Course neighborhood plan unavailable: missing city scope for a regional trip')
                return fallback
        return tuple(
            DayAreaPlan(base_city=day.base_city if draft.scope == 'region' else city, neighborhood=day.neighborhood)
            for day in draft.days
        )
    except Exception as error:  # noqa: BLE001 - optional area planning must allow daily drafting
        logger.info('Course neighborhood plan unavailable: error=%s', type(error).__name__)
        return fallback
