"""Define internal model proposals and request-local LangGraph state.

These schemas do not change the public course API."""

import re
from collections import Counter
from typing import Annotated, Literal, Self, TypedDict

from pydantic import (
    BaseModel,
    Field,
    ModelWrapValidatorHandler,
    OnErrorOmit,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)

from app.agent.course_area_plan import DayAreaPlan
from app.agent.tools.verified_maps import (
    Destination,
    VerifiedPlace,
    meal_category_supported,
)
from app.schemas.course import (
    CourseRequestSchema,
    CourseSchema,
)
from app.schemas.course_anchors import AnchorCandidates
from app.schemas.course_candidates import NamedPlaceCandidate
from app.services.course_anchor_selection import ResolvedCourseAnchors
from app.services.course_candidate_batches import ScopedCandidateQueryKey
from app.services.course_display_diagnostics import DisplayStageResult
from app.services.course_meal_diagnostics import MealCheck
from app.services.place_categories import CandidateCategory


class CourseGenerationError(ValueError):
    """Insufficient matched visits remain after the bounded recovery attempts."""

    def __init__(self, message: str, *, code: str, missing_slots: list[dict[str, int]]) -> None:
        super().__init__(message)
        self.code = code
        self.missing_slots = missing_slots


# Reject common drink/dessert endings, not ingredients in a main dish. ID-only
# Maps queries cannot verify actual menus, so the proposal still supplies the evidence.
_NON_MEAL_MENU = re.compile(
    r"(?:커피|아메리카노|라떼|카푸치노|에스프레소|음료|주스|스무디|밀크티|아이스티|에이드|레모네이드|홍차|녹차|"
    r"디저트|(?<!팬)케이크|타르트|파르페|쿠키|아이스크림|빙수|마카롱|티라미수)(?:세트|한잔)?$|"
    r"^(?:음식|식사|메뉴|메인|요리|점심|저녁|주식|브런치)+(?:류|제공|가능|가능함)?$|"
    r"^(?:차|없음|미확인|unknown|none|n/a)$|"
    r"\b(?:coffee|americano|cappuccino|latte|tea|espresso|juice|lemonade|dessert|cake|tart|parfait|cookies?|ice cream)$",
    re.IGNORECASE,
)


def _meal_eligible(category: object, meal: str, menu: object) -> bool:
    """Keep only compatible categories and require a proposed main dish for meal cafés."""
    if not isinstance(category, str) or not meal_category_supported(category, meal):
        return False
    if category != "CAFE" or meal not in ("lunch", "dinner"):
        return True
    if not isinstance(menu, str) or not 1 < len(menu.strip()) <= 80:
        return False
    label = re.sub(r"(?<=[가-힣])\s+(?=[가-힣])", "", menu.strip())
    return any(char.isalpha() for char in label) and not _NON_MEAL_MENU.search(label)


class Candidate(NamedPlaceCandidate):
    """Internal proposal; contains no invented map facts or arrival times."""

    category: CandidateCategory = Field(description="Itinerary category for an ordinary visit")
    stay_minutes: int = Field(default=60, ge=15, le=240)
    cost: int = Field(default=0, ge=0)
    meal: Literal["none", "breakfast", "lunch", "dinner"] = "none"
    meal_menu: str | None = Field(default=None, description="Main dish proposed for a café lunch or dinner")

    @model_validator(mode="after")
    def _check_meal_role(self) -> Self:
        """Reject impossible meal assignments before scheduling any lookups."""
        if not _meal_eligible(self.category, self.meal, self.meal_menu):
            raise ValueError("Category does not support the requested meal")
        return self


_MAX_EXACT_JSON_INTEGER = 2**53 - 1
type _PositiveKrw = Annotated[int, Field(gt=0, le=_MAX_EXACT_JSON_INTEGER, strict=True)]


def _positive_krw(value: object) -> int | None:
    """Keep whole-KRW estimates and leave invalid amounts unestimated."""
    return value if type(value) is int and 0 < value <= _MAX_EXACT_JSON_INTEGER else None


class TransportEstimate(BaseModel):
    """Estimate one intercity leg from or back to the assumed origin."""

    mode: Literal["air", "ground", "none"]
    cost_krw: _PositiveKrw | None = Field(default=None, description="Estimated one-way cost for all travelers in KRW")

    @field_validator("cost_krw", mode="before")
    @classmethod
    def _clean_amount(cls, value: object) -> int | None:
        return _positive_krw(value)

    @model_validator(mode="after")
    def _clear_inapplicable_amount(self) -> Self:
        if self.mode == "none":
            self.cost_krw = None
        return self


class DayTravelEstimate(BaseModel):
    """Keep optional LLM estimates independent from the visits for the date."""

    arrival_transport: TransportEstimate | None = Field(default=None, description="First day's transport from Seoul")
    departure_transport: TransportEstimate | None = Field(default=None, description="Last day's transport back to Seoul")
    lodging_cost: _PositiveKrw | None = Field(default=None, description="Estimated cost of one room for this night's stay in KRW")

    @field_validator("arrival_transport", "departure_transport", mode="before")
    @classmethod
    def _clean_optional_leg(cls, value: object) -> TransportEstimate | None:
        if value is None:
            return None
        try:
            return TransportEstimate.model_validate(value)
        except ValidationError:
            return None

    @field_validator("lodging_cost", mode="before")
    @classmethod
    def _clean_lodging_amount(cls, value: object) -> int | None:
        return _positive_krw(value)


class DraftDay(BaseModel):
    """Carry a day's visits, optional anchors, and travel estimates."""

    # Even an empty cleaned list can carry valid anchors and costs into the refill.
    candidates: list[OnErrorOmit[Candidate]] = Field(max_length=12)
    anchor_candidates: AnchorCandidates = Field(default_factory=AnchorCandidates)
    travel_estimate: DayTravelEstimate = Field(default_factory=DayTravelEstimate)
    _invalid_meal_counts: dict[str, int] = PrivateAttr(default_factory=dict)

    @property
    def invalid_meal_counts(self) -> dict[str, int]:
        """Count invalid meal assignments omitted during parsing without retaining their names."""
        return self._invalid_meal_counts

    @model_validator(mode="wrap")
    @classmethod
    def _track_invalid_meals(cls, data: object, handler: ModelWrapValidatorHandler[Self]) -> Self:
        day = handler(data)
        if isinstance(data, dict) and isinstance(data.get("candidates"), list):
            day._invalid_meal_counts = dict(Counter(
                meal for item in data["candidates"]
                if isinstance(item, dict)
                and (meal := item.get("meal")) in ("lunch", "dinner")
                and not _meal_eligible(item.get("category"), meal, item.get("meal_menu"))
            ))
        return day

    @field_validator("travel_estimate", mode="before")
    @classmethod
    def _ignore_invalid_estimate(cls, value: object) -> object:
        return value if isinstance(value, (dict, DayTravelEstimate)) else {}


class CourseDraft(BaseModel):
    title: str
    tags: list[str] = Field(default_factory=list)
    days: list[DraftDay]


type Visit = tuple[Candidate, VerifiedPlace]


class CourseState(TypedDict, total=False):
    """Retain matched visits, completed dates and request-local lookup results."""

    request: CourseRequestSchema
    destination: Destination
    deadline: float
    planning_seed: str
    area_plan: tuple[DayAreaPlan, ...]
    day_search_destinations: tuple[Destination, ...]
    attempt: int
    drafts: dict[int, list[Candidate]]
    selected_by_day: dict[int, list[Visit]]
    completed_days: set[int]
    meal_refills: dict[int, int]
    rejected_meals: dict[int, list[Candidate]]
    meal_checks: dict[tuple[int, str], MealCheck]
    place_cache: dict[ScopedCandidateQueryKey, VerifiedPlace | None]
    recent_profiles: list[dict]
    anchor_candidates: dict[int, AnchorCandidates]
    anchor_selection: ResolvedCourseAnchors
    travel_estimates: dict[int, DayTravelEstimate]
    course: CourseSchema
    display_diagnostics: dict[str, DisplayStageResult]


class PartialDraftError(TimeoutError):
    """Retain completed day proposals when a subset of model calls failed."""

    def __init__(
        self,
        days: dict[int, DraftDay],
        errors: dict[int, Exception],
    ) -> None:
        super().__init__("Some daily candidate calls did not complete")
        self.days, self.errors = days, errors
