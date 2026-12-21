"""Exercise the recommendation boundary without network calls."""

import asyncio
import json
from uuid import uuid4

import pytest

from app.services.behavior_service import _summarize_profile
from tests.test_taste_summary import draft_for, three_interest_context


def output(context, country, city, reason="산책을 즐길 수 있어요."):
    draft = draft_for(json.dumps(context.model_input())).model_dump()
    draft["recommendCity"].update(countryName=country, cityName=city, reason=reason)
    return draft


@pytest.mark.asyncio
@pytest.mark.parametrize(("country", "city", "expected"), [
    ("Taiwan", "Taipei", ("대만", "타이베이")),
    ("대만", "TAI-PEI", ("대만", "타이베이")),
    ("united states", "Los Angeles", ("미국", "로스앤젤레스")),
    ("베트남", "Ho Chi Minh City", ("베트남", "호치민")),
    ("인도네시아", "Bali", ("인도네시아", "발리")),
    ("필리핀", "Boracay", ("필리핀", "보라카이")),
    ("홍콩", "Hong Kong", ("홍콩", "홍콩")),
])
async def test_official_names_are_resolved_once(mocker, country, city, expected):
    _, _, context = three_interest_context()
    model = mocker.patch("app.services.behavior_service.generate_taste_summary",
                         return_value=output(context, country, city))
    result = await _summarize_profile(context, uuid4())
    assert (result.recommendCity.countryName, result.recommendCity.cityName) == expected
    assert result.recommendCity.reason == "산책을 즐길 수 있어요."
    assert model.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("country", "city"), [
    ("중국", "타이베이"), ("타이완", "타이베이"), ("대만", "Taipei City"), ("미국", "LA"),
])
async def test_unregistered_pair_retries_once_and_only_replaces_city(mocker, country, city):
    _, _, context = three_interest_context()
    invalid = output(context, country, city)
    revised = output(context, "일본", "오사카", "시장에서 먹거리를 즐겨요.")
    mocker.patch("app.services.behavior_service.generate_taste_summary", return_value=invalid)
    model = mocker.patch("app.services.behavior_service.regenerate_city", return_value=revised["recommendCity"])
    user_id = uuid4()
    result = await _summarize_profile(context, user_id)
    assert result.intro == invalid["intro"]
    assert result.recommendCity.model_dump() == revised["recommendCity"]
    assert model.await_count == 1
    assert model.await_args.kwargs["user_id"] == user_id
    assert {"countryName": "일본", "cityName": "오사카"} in json.loads(model.await_args.args[0])["retryDestinations"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [None, TimeoutError(), ValueError("invalid")])
async def test_invalid_second_choice_or_error_preserves_analysis(mocker, failure):
    _, _, context = three_interest_context()
    invalid = output(context, "대만", "타이베", "잘못된 도시에 대한 설명")
    mocker.patch("app.services.behavior_service.generate_taste_summary", return_value=invalid)
    model = mocker.patch("app.services.behavior_service.regenerate_city",
                         return_value=invalid["recommendCity"], side_effect=failure)
    result = await _summarize_profile(context, uuid4())
    assert model.await_count == 1
    assert result.recommendCity.reason != invalid["recommendCity"]["reason"]
    assert result.intro == invalid["intro"]
    assert len(result.types) == 3
    options = json.loads(model.await_args.args[0])["retryDestinations"]
    assert result.recommendCity.model_dump(exclude={"reason"}) in options


@pytest.mark.asyncio
async def test_skip_retry_near_deadline(mocker):
    _, _, context = three_interest_context()
    model = mocker.patch("app.services.behavior_service.generate_taste_summary",
                         return_value=output(context, "일본", "서울"))
    retry = mocker.patch("app.services.behavior_service.regenerate_city")
    result = await _summarize_profile(context, uuid4(), deadline=asyncio.get_running_loop().time() + 0.01)
    assert model.await_count == 1
    retry.assert_not_awaited()
    assert result.recommendCity.countryName != "일본" or result.recommendCity.cityName != "서울"


def test_snapshot_round_trips_every_official_name():
    from app.schemas.taste_summary import CityRecommendation
    from app.services.destinations import DATA, resolve_city

    def rows(name):
        for row in (DATA / f"{name}.tsv").read_text(encoding="utf-8").splitlines():
            if row and not row.startswith("#"):
                yield row.split("\t")

    countries = {code: (ko, en) for code, ko, en, *_ in rows("countries")}
    seen = set()
    for _, ko, en, country, _ in rows("cities"):
        seen.add(country)
        for country_name, city in zip(countries[country], (ko, en), strict=True):
            recommendation = CityRecommendation(countryName=country_name, cityName=city, reason="테스트")
            resolved = resolve_city(recommendation)
            assert resolved is not None
            assert (resolved.countryName, resolved.cityName) == (countries[country][0], ko)
    assert seen == set(countries)
    assert len(countries) == 203


def test_fallback_uses_only_supported_interests():
    from app.services.destinations import fallback_city

    assert fallback_city(["BEACH", "FOOD"]).cityName == "부산"
    assert fallback_city(["FOOD", "BEACH"]).cityName == "오사카"
    assert fallback_city([]).cityName == "서울"
