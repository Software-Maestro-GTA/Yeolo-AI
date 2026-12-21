"""Resolve travel destinations using the packaged BE snapshot, without external lookups."""

import unicodedata
from collections.abc import Iterator
from functools import cache
from pathlib import Path

from app.schemas.taste_summary import CityRecommendation

DATA = Path(__file__).resolve().parents[1] / "data/locations"


def _key(value: str) -> str:
    """Match SearchKeys.normalize for the registered destination names."""
    folded = "".join(c for c in unicodedata.normalize("NFD", value) if unicodedata.category(c) != "Mn")
    return "".join(c.lower() for c in unicodedata.normalize("NFC", folded) if c.isalpha() or c.isdecimal())


def _rows(name: str) -> Iterator[list[str]]:
    with (DATA / f"{name}.tsv").open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip() and not line.startswith("#"):
                yield line.rstrip("\r\n").split("\t")


@cache
def _index() -> tuple[dict[str, str], dict[tuple[str, str], tuple[str, str]]]:
    """Reject broken links or ambiguous names instead of picking a row by file order."""
    countries: dict[str, str] = {}
    cities: dict[tuple[str, str], tuple[str, str]] = {}
    country_names: dict[str, str] = {}
    for code, ko, en, *_ in _rows("countries"):
        country_names[code] = ko
        for name in (ko, en):
            key = _key(name)
            if not key or countries.setdefault(key, code) != code:
                raise ValueError(f"Invalid country entry: {code} {name}")

    for city_id, ko, en, code, _ in _rows("cities"):
        pair = country_names[code], ko
        for name in (ko, en):
            key = _key(name)
            if not key or cities.setdefault((code, key), pair) != pair:
                raise ValueError(f"Invalid city entry: {city_id} {name}")
    return countries, cities


def resolve_city(city: CityRecommendation) -> CityRecommendation | None:
    """Resolve both names exactly in the same territory, returning Korean display names."""
    countries, cities = _index()
    country = countries.get(_key(city.countryName))
    pair = cities.get((country, _key(city.cityName))) if country else None
    if pair is None:
        return None
    return CityRecommendation(countryName=pair[0], cityName=pair[1], reason=city.reason)


# Only used when the first choice cannot be booked as a course. The last entry
# makes no assumptions about the user's interests.
OPTIONS = (
    ({"CAFE_DESSERT", "CULTURE"}, "프랑스", "파리", "미술관과 골목 카페를 함께 둘러볼 수 있어요."),
    ({"BEACH"}, "대한민국", "부산", "해변 산책과 바다 풍경을 즐길 수 있어요."),
    ({"NATURE", "OUTDOOR", "WELLNESS"}, "대한민국", "제주", "오름과 해안 산책로에서 자연을 가까이 만날 수 있어요."),
    ({"FOOD"}, "일본", "오사카", "시장과 골목에서 다양한 지역 음식을 맛볼 수 있어요."),
    ({"SHOPPING", "NIGHTLIFE"}, "일본", "도쿄", "개성 있는 상점과 번화가의 야경을 함께 즐길 수 있어요."),
    ({"HISTORY", "EXPERIENCE"}, "대만", "타이베이", "오래된 사원과 전통 시장에서 지역 문화를 경험할 수 있어요."),
    (set(), "대한민국", "서울", "고궁과 시장, 산책로를 한 도시에서 두루 즐길 수 있어요."),
)


@cache
def retry_options() -> dict[tuple[str, str], CityRecommendation]:
    """Validate the fallback pool against the same snapshot as the initial choice."""
    choices = {}
    for _, country, name, reason in OPTIONS:
        city = resolve_city(CityRecommendation(countryName=country, cityName=name, reason=reason))
        if city is None or (city.countryName, city.cityName) != (country, name):
            raise ValueError(f"Unregistered fallback: {country} {name}")
        choices[country, name] = city
    return choices


def fallback_city(interests: list[str]) -> CityRecommendation:
    """Use the strongest supported interest with a curated reason, or a neutral option."""
    for interest in interests:
        for codes, country, name, _ in OPTIONS:
            if interest in codes:
                return retry_options()[country, name]
    return retry_options()["대한민국", "서울"]
