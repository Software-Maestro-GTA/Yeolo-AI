"""Define internal model proposals and request-local LangGraph state.

These schemas do not change the public course API."""

from typing import Annotated, Literal, Self, TypedDict

from pydantic import (
    BaseModel,
    Field,
    OnErrorOmit,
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
from app.services.place_categories import CandidateCategory


class CourseGenerationError(ValueError):
    """Insufficient matched visits remain after the bounded recovery attempts."""

    def __init__(self, message: str, *, code: str, missing_slots: list[dict[str, int]]) -> None:
        super().__init__(message)
        self.code = code
        self.missing_slots = missing_slots


class Candidate(NamedPlaceCandidate):
    """Internal proposal; contains no invented map facts or arrival times."""

    category: CandidateCategory = Field(description="Itinerary category for an ordinary visit")
    stay_minutes: int = Field(default=60, ge=15, le=240)
    cost: int = Field(default=0, ge=0)
    meal: Literal["none", "breakfast", "lunch", "dinner"] = "none"

    @model_validator(mode="after")
    def _check_meal_role(self) -> Self:
        """Reject impossible meal assignments before scheduling any lookups."""
        if not meal_category_supported(self.category, self.meal):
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
    candidates: list[OnErrorOmit[Candidate]] = Field(max_length=10)
    anchor_candidates: AnchorCandidates = Field(default_factory=AnchorCandidates)
    travel_estimate: DayTravelEstimate = Field(default_factory=DayTravelEstimate)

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
    meal_refill_days: set[int]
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
