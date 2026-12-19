"""Keep optional date-specific airport and lodging proposals separate from visits.

These names are unverified model candidates, never supplier or Maps identities.
Malformed optional proposals are discarded without invalidating daily visits.
"""

from typing import Any

from pydantic import (
    BaseModel,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from app.schemas.course_candidates import NamedPlaceCandidate


class NamedLodgingCandidate(NamedPlaceCandidate):
    """A property name to verify independently of room availability or prices."""


class AirportCandidate(NamedPlaceCandidate):
    """An airport proposal whose IATA/name agreement still requires verification."""

    iata_code: str = Field(pattern=r"^[A-Z]{3}$", strict=True)

    @field_validator("iata_code", mode="before")
    @classmethod
    def normalize_iata(cls, value: Any) -> Any:
        """Keep valid code hints despite whitespace/case; never invent a code."""
        return value.strip().upper() if isinstance(value, str) else value


class AnchorCandidates(BaseModel):
    """Bound one date's optional proposals to two valid entries for each role.

    Parsing drops malformed entries and excess alternatives. The existing model
    retry budget is reserved for required daily visits, not optional anchors.
    """

    arrival_airports: list[AirportCandidate] = Field(
        default_factory=list, max_length=2, description="Destination arrival airport alternatives for the first date",
    )
    departure_airports: list[AirportCandidate] = Field(
        default_factory=list, max_length=2, description="Destination departure airport alternatives for the last date",
    )
    lodgings: list[NamedLodgingCandidate] = Field(
        default_factory=list, max_length=2, description="Accommodation alternatives for the night after this date",
    )

    @model_validator(mode="before")
    @classmethod
    def optional_payload(cls, value: Any) -> Any:
        """Treat missing or malformed optional payloads as an empty proposal."""
        return value if isinstance(value, (dict, cls)) else {}

    @field_validator("arrival_airports", "departure_airports", "lodgings", mode="before")
    @classmethod
    def valid_entries(cls, value: Any, info: ValidationInfo) -> list[NamedPlaceCandidate]:
        """Keep at most two validated candidates without losing valid siblings."""
        if not isinstance(value, list):
            return []
        schema = NamedLodgingCandidate if info.field_name == "lodgings" else AirportCandidate
        candidates: list[NamedPlaceCandidate] = []
        seen: set[str] = set()
        for item in value:
            try:
                candidate = schema.model_validate(item)
            except ValidationError:
                continue
            key = (
                candidate.iata_code
                if isinstance(candidate, AirportCandidate)
                else candidate.name.casefold()
            )
            if key in seen:
                continue
            seen.add(key)
            candidates.append(candidate)
            if len(candidates) == 2:
                break
        return candidates
