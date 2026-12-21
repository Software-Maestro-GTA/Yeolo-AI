"""Names shared by ordinary visits, accommodations and airport proposals."""

from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints, field_validator


class NamedPlaceCandidate(BaseModel):
    """Keep the Maps search term independent of the label shown in the itinerary."""

    name: Annotated[str, StringConstraints(strip_whitespace=True, strict=True, min_length=1, max_length=160)]
    display_name: str = Field(default="", description="Korean display name including branch or terminal")

    @field_validator("display_name", mode="before")
    @classmethod
    def _clean_label(cls, value: object) -> str:
        """Allow a missing or malformed label to fall back to the search name."""
        return value.strip() if isinstance(value, str) else ""
