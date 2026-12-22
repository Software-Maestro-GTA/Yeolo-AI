"""Count meal candidates and Maps sends without storing queries or venue IDs."""

import logging
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass, field

from app.core.request_logging import request_outcome

logger = logging.getLogger(__name__)


@dataclass
class MealCheck:
    """Diagnostics for one missing meal on one date in one draft round."""

    rejections: Counter[str] = field(default_factory=Counter)
    matches: Counter[str] = field(default_factory=Counter)
    maps_requests: int = 0
    draft_failed: bool = False

    def log(
        self, *, total_days: int, day: int, meal: str, draft_round: int,
        selected_match: str | None, next_action: str,
    ) -> None:
        """Emit a slot summary and retain only numeric causes for the final error."""
        rejected = self.rejections.total()
        accepted = self.matches.total()
        reasons = self.rejections.copy()
        if self.draft_failed:
            reasons["draft_failed"] += 1
        elif not accepted and not rejected:
            reasons["no_candidate"] += 1
        outcome = request_outcome.get()
        if outcome is not None and not selected_match:
            outcome.meal_rejections.setdefault((day, meal), Counter()).update(reasons)
        # One name returning no hits is not a rejection of the candidate.
        missing_labels = {
            label: self.matches[kind] for kind, label in (
                ("local_only", "display_name_not_found"), ("display_only", "local_name_not_found"),
            ) if self.matches[kind]
        }
        logger.info("Meal verification result", extra={
            "event": "meal_verification_summary", "total_days": total_days,
            "day": day, "meal": meal, "draft_round": draft_round,
            "candidate_count": accepted + rejected, "accepted_count": accepted,
            "fallback_count": self.matches["local_only"] + self.matches["display_only"],
            "rejected_count": rejected, "rejection_reasons": dict(reasons),
            "match_counts": dict(self.matches), "selected_match": selected_match, "missing_labels": missing_labels or None,
            "maps_requests": self.maps_requests, "next_action": next_action,
        })


# Child tasks for the two labels inherit the same slot, including any HTTP retries.
current_meal: ContextVar[MealCheck | None] = ContextVar("current_meal", default=None)
