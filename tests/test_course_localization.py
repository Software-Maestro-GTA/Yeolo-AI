"""Verify Korean course progress messages for legacy language inputs."""

import re

import pytest

from app.services import course_localization


@pytest.mark.parametrize(
    "language", ["en", "ja", "zh-CN", "zh-TW", "fr", "es", "de", "pt"]
)
def test_stage_keys_and_quote_budget_notices_are_always_korean(language):
    stage = course_localization.progress_message(
        language, "verify_places"
    )
    plan = course_localization.progress_message(language, "plan_areas")
    quote = course_localization.progress_message(
        language, "quote_estimated", items=("transport", "lodging")
    )
    budget = course_localization.progress_message(
        language, "budget_over", total=120000, budget=100000
    )
    assert all(re.search(r"[가-힣]", message) for message in (stage, plan, quote, budget))
    assert "120,000" in budget and "100,000" in budget
    assert "{items}" not in quote
    assert quote != 'quote_estimated'
