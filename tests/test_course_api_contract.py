"""Verify API-AI-2 through HTTP, the real graph and final SSE serialization.

LLM proposals and Maps HTTP are isolated; endpoint, service,
planning, history and public response serialization remain real.
"""

import json
import logging
import math
from copy import deepcopy
from unittest.mock import AsyncMock

import httpx
import pytest

from app.agent.tools.verified_maps import VerifiedMapsProvider
from app.core.config import settings
from app.core.logger import JsonLogFormatter
from app.main import app
from tests.test_course_graph import graph_dependencies as _graph_dependencies

graph_dependencies = _graph_dependencies
API_KEY = "offline-internal-key"
CATEGORIES = {"FOOD", "CAFE", "SPOT", "CULTURE", "NATURE", "ACTIVITY", "NIGHTLIFE", "LODGING", "AIRPORT"}


@pytest.fixture(autouse=True)
def api_configuration(mocker, tmp_path):
    """Keep authentication and history independent of developer configuration."""
    mocker.patch.object(settings, "INTERNAL_API_KEY", API_KEY)
    mocker.patch.object(settings, "GOOGLE_MAPS_API_KEY", "offline-google-key")
    mocker.patch.object(settings, "COURSE_HISTORY_PATH", str(tmp_path / "api-history.sqlite3"))


@pytest.fixture
def api_request():
    return {
        "userId": "550e8400-e29b-41d4-a716-446655440000", "language": "ko", "mbti": "INTJ",
        "tripCondition": {
            "destinationCountry": "대한민국", "destinationCity": "서울",
            "startDate": "2027-01-10", "totalDays": 1, "budget": 900000,
        },
    }


def parse_sse(response):
    """Parse emitted event/data frames without treating keep-alives as events."""
    frames = []
    for frame in response.text.split("\n\n"):
        if not frame or frame.startswith(":"):
            continue
        lines = frame.splitlines()
        assert len(lines) == 2
        assert lines[0].startswith("event: ") and lines[1].startswith("data: ")
        frames.append((lines[0][7:], json.loads(lines[1][6:])))
    return frames


def assert_number(value):
    assert type(value) in (int, float) and math.isfinite(value)


def assert_complete_contract(payload):
    """Check the supplied API fields and JSON types before model coercion."""
    assert set(payload) == {"course"}
    course = payload["course"]
    assert set(course) == {
        "title", "destinationCountry", "destinationCity", "startDate", "totalDays",
        "totalCost", "tags", "itinerary",
    }
    for key in ("title", "destinationCountry", "destinationCity", "startDate"):
        assert isinstance(course[key], str) and course[key]
    assert_number(course["totalDays"])
    assert_number(course["totalCost"])
    assert course["totalCost"] >= 0
    assert isinstance(course["tags"], list) and all(isinstance(tag, str) for tag in course["tags"])
    assert set(course["itinerary"]) == {"days"}
    assert isinstance(course["itinerary"]["days"], list)
    for day in course["itinerary"]["days"]:
        assert set(day) == {"day", "date", "stops"}
        assert_number(day["day"])
        assert isinstance(day["date"], str)
        assert isinstance(day["stops"], list) and day["stops"]
        for stop in day["stops"]:
            assert set(stop) == {"sequence", "stayMinutes", "memo", "reason", "cost", "place"}
            for key in ("sequence", "stayMinutes", "cost"):
                assert_number(stop[key])
            assert stop["cost"] >= 0 and stop["stayMinutes"] > 0
            for key in ("memo", "reason"):
                assert isinstance(stop[key], str)
            # Missing reviewed copy is explicit; neither field is fabricated.
            place = stop["place"]
            assert set(place) == {"placeId", "placeName", "category"}
            assert all(isinstance(place[key], str) and place[key] for key in ("placeId", "placeName"))
            assert place["category"] in CATEGORIES


@pytest.mark.asyncio
@pytest.mark.parametrize(('copy_available', 'country_label', 'total_cost'), [
    (False, '대한민국', 35_000),
    (True, 'South Korea', 35_000),
    ('reason_only', '대한민국', 35_000),
    pytest.param(False, 'New Country Label', 35_000, id='country-name-without-a-fixed-price'),
])
async def test_production_endpoint_graph_and_serializer_emit_exact_public_contract(
    api_request, graph_dependencies, mocker, copy_available, country_label, total_cost, caplog,
):
    """Exercise the HTTP boundary with Google ID results and optional approved copy."""
    caplog.set_level('INFO')
    api_request['language'] = 'ja'
    api_request['tripCondition']['destinationCountry'] = country_label
    _, _, llm, draft, venues = graph_dependencies
    if copy_available:
        async def approved_copy(request, course, **kwargs):
            for day in course.itinerary.days:
                for stop in day.stops:
                    stop.reason = f'{stop.place.placeName}의 검토된 방문 경험'
                    stop.memo = '' if copy_available == 'reason_only' else f'{stop.place.placeName}의 검토된 방문 행동'
            return course

        mocker.patch('app.agent.course_nodes.write_place_copy', side_effect=approved_copy)

    museum = draft.days[0].candidates[0]
    museum.display_name = '서울 시립미술관 본관'
    search_ids = {name: venue.place.placeId.removeprefix('places/') for name, venue in venues.items()}
    searches = []

    def respond(outgoing):
        assert outgoing.method == "POST"
        assert str(outgoing.url) == "https://places.googleapis.com/v1/places:searchText"
        assert outgoing.headers["X-Goog-FieldMask"] == "places.id"
        query = json.loads(outgoing.content)["textQuery"]
        name, context = query.split(", ", 1)
        assert context == f'서울, {country_label}'
        searches.append(name)
        return httpx.Response(200, json={"places": [{"id": search_ids[name]}]})

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(respond)) as maps_client,
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        factory = mocker.patch(
            "app.agent.course_graph.VerifiedMapsProvider",
            side_effect=lambda **kwargs: VerifiedMapsProvider(client=maps_client, api_key="offline", **kwargs),
        )
        response = await client.post(
            "/internal/ai/courses", json=api_request,
            headers={"X-Internal-Api-Key": API_KEY, "Accept-Language": "ko"},
        )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    record, = [r for r in caplog.records if getattr(r, 'event', None) == 'request_completed']
    assert record.outcome == 'success' and record.status_code == 200
    assert record.stage == 'deliver_course' and record.failure_code is None
    metrics, = [r for r in caplog.records if getattr(r, 'event', None) == 'course_maps_summary']
    assert metrics.maps_requests == len(searches) and metrics.maps_errors == 0
    assert record.request_id == response.headers['x-request-id']
    frames = parse_sse(response)
    assert len(frames) > 1 and frames[-1][0] == "complete"
    assert [event for event, _ in frames].count("complete") == 1
    for event, data in frames[:-1]:
        assert event == "progress" and set(data) == {"step", "message"}
        assert data["step"] == "GENERATING_ROUTE"
        assert isinstance(data["message"], str) and data["message"]

    assert_complete_contract(frames[-1][1])
    course = frames[-1][1]["course"]
    assert course["destinationCountry"] == country_label
    assert course["totalCost"] == total_cost
    assert course["startDate"] == course["itinerary"]["days"][0]["date"] == api_request["tripCondition"]["startDate"]
    assert course["totalDays"] == len(course["itinerary"]["days"]) == 1
    stops = course["itinerary"]["days"][0]["stops"]
    if copy_available == 'reason_only':
        assert all(stop['reason'].endswith('검토된 방문 경험') and stop['memo'] == '' for stop in stops)
    elif copy_available:
        assert all(stop['reason'].endswith('검토된 방문 경험') and stop['memo'].endswith('검토된 방문 행동') for stop in stops)
    else:
        assert all(stop['reason'] == stop['memo'] == '' for stop in stops)
    assert len(stops) == 5
    assert {stop["place"]["placeId"] for stop in stops} == set(search_ids.values())
    assert [stop["sequence"] for stop in stops] == [1, 2, 3, 4, 5]
    expected_names = {identifier: name for name, identifier in search_ids.items()}
    expected_names[search_ids[museum.name]] = museum.display_name
    assert {stop["place"]["placeId"]: stop["place"]["placeName"] for stop in stops} == expected_names
    assert {stop["place"]["category"] for stop in stops} == {"SPOT", "FOOD"}
    assert sorted(searches) == sorted(search_ids)
    llm.assert_awaited_once()
    assert llm.call_args.args[0].language == 'ko'
    assert factory.call_args.kwargs['language'] == 'ko'
    factory.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", ["language", "budget", "preference", "calendar", "destinationCity", "destinationCountry"])
async def test_pre_stream_bad_request_matches_json_error_envelope(api_request, invalid):
    payload = deepcopy(api_request)
    if invalid == "language":
        payload.pop("language")
    elif invalid == "budget":
        payload["tripCondition"].pop("budget")
    elif invalid == "preference":
        payload["mbti"] = None
    elif invalid == "calendar":
        payload["tripCondition"]["startDate"] = "2027-02-30"
    else:
        payload["tripCondition"][invalid] = "  "
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/internal/ai/courses", json=payload, headers={"X-Internal-Api-Key": API_KEY})
    assert response.status_code == 400
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == {"status": 400, "message": "코스 생성 조건이 올바르지 않습니다.", "data": None}


@pytest.mark.asyncio
@pytest.mark.parametrize("key", [None, "wrong-key"])
async def test_pre_stream_authentication_error_matches_json_error_envelope(api_request, key):
    headers = {} if key is None else {"X-Internal-Api-Key": key}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/internal/ai/courses", json=api_request, headers=headers)
    assert response.status_code == 401
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == {"status": 401, "message": "내부 인증 실패", "data": None}


@pytest.mark.asyncio
async def test_pre_stream_server_configuration_error_matches_json_error_envelope(api_request, mocker, caplog):
    mocker.patch.object(settings, "GOOGLE_MAPS_API_KEY", "")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/internal/ai/courses", json=api_request, headers={"X-Internal-Api-Key": API_KEY})
    assert response.status_code == 500
    record, = [r for r in caplog.records if getattr(r, 'event', None) == 'request_completed']
    assert record.stage == "preflight" and record.error_status == 500
    assert record.operation == "course_generation" and record.request_id == response.headers["x-request-id"]
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == {"status": 500, "message": "AI 코스 생성 설정을 확인할 수 없습니다.", "data": None}


@pytest.mark.asyncio
async def test_post_stream_failure_closes_without_a_success_event(api_request, mocker, caplog):
    """Document current streaming errors; HTTP status cannot change after start."""
    mocker.patch("app.agent.course_nodes.draft_candidates", new_callable=AsyncMock,
                 side_effect=RuntimeError("Model response failed; private diagnostic"))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/internal/ai/courses", json=api_request, headers={"X-Internal-Api-Key": API_KEY})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    frames = parse_sse(response)
    assert frames and all(event == "progress" for event, _ in frames)
    assert frames[-1][1] == {"step": "GENERATING_ROUTE", "message": "여행 코스를 완성하지 못했습니다. 잠시 후 다시 시도해 주세요."}
    assert all(set(data) == {"step", "message"} and data["step"] == "GENERATING_ROUTE" for _, data in frames)
    assert "private diagnostic" not in response.text
    record, = [r for r in caplog.records if getattr(r, 'event', None) == 'request_completed']
    assert record.outcome == 'failure' and record.status_code == 200
    entry = json.loads(JsonLogFormatter().format(record))
    assert entry["service"] == "yeolo-ai" and entry["operation"] == "course_generation"
    assert entry["failure_code"] == "RuntimeError" and entry["stage"] == "draft"
    assert entry["draft_round"] == 1 and entry["error_status"] == 500
    assert "private diagnostic" not in str(entry)
    assert "course_nodes.py" in entry["exception"]
    assert record.exc_info and 'Traceback' in logging.Formatter().formatException(record.exc_info)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["missing_dinner", "maps_auth", "recovered"])
async def test_cloudwatch_course_outcome_includes_graph_diagnostics(
    api_request, graph_dependencies, mocker, stdout_logs, failure,
):
    """Exercise graph retries, HTTP 200 failures and correlation through JSON stdout."""
    _, _, llm, draft, venues = graph_dependencies
    dinner = next(c for c in draft.days[0].candidates if c.meal == "dinner")
    if failure == "recovered":
        retry = draft.model_copy(deep=True)
        next(c for c in retry.days[0].candidates if c.meal == "dinner").name = "대체 식당"
        llm.side_effect = [draft, retry]

    def respond(outgoing):
        name = json.loads(outgoing.content)["textQuery"].split(", ", 1)[0]
        if name == dinner.name:
            if failure == "maps_auth":
                return httpx.Response(403, json={"error": "private maps detail"})
            return httpx.Response(200, json={"places": []})
        place_id = "replacement" if name == "대체 식당" else venues[name].place.placeId.removeprefix("places/")
        return httpx.Response(200, json={"places": [{"id": place_id}]})

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(respond)) as maps_client,
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        mocker.patch(
            "app.agent.course_graph.VerifiedMapsProvider",
            side_effect=lambda **kwargs: VerifiedMapsProvider(client=maps_client, api_key="offline", **kwargs),
        )
        response = await client.post(
            "/internal/ai/courses", json=api_request, headers={"X-Internal-Api-Key": API_KEY},
        )

    logs = [json.loads(line) for line in stdout_logs.getvalue().splitlines()]
    events = [entry for entry in logs if entry.get("event")]
    assert {entry["request_id"] for entry in events} == {response.headers["x-request-id"]}
    assert all(entry["service"] == "yeolo-ai" and entry["operation"] == "course_generation" for entry in events)
    assert all(secret not in stdout_logs.getvalue() for secret in (
        API_KEY, api_request["userId"], dinner.name, "private maps detail",
    ))
    summary, = [entry for entry in events if entry["event"] == "request_completed"]
    lookup = next(entry for entry in events if entry["event"] == "course_lookup_failures")
    assert lookup["stage"] == "verify_places" and lookup["draft_round"] == 1
    assert response.status_code == summary["status_code"] == 200
    assert summary["total_days"] == 1
    if failure == "recovered":
        assert summary["outcome"] == "success" and summary["draft_round"] == 2
        assert "failure_code" not in summary and "missing_slots" not in summary
        assert "meal_rejections" not in summary
        assert "event: complete" in response.text
        return

    assert summary["outcome"] == "failure" and summary["level"] == "ERROR"
    assert summary["error_status"] == 500 and "event: complete" not in response.text
    if failure == "maps_auth":
        assert summary["failure_code"] == "maps_unauthorized"
        assert lookup["lookup_failures"] == {"maps_api_error": 1}
        assert summary["stage"] == "verify_places" and summary["provider_status"] == 403
    else:
        assert lookup["lookup_failures"] == {"not_found": 1}
        assert summary["failure_code"] == "meal_refill_exhausted"
        assert summary["stage"] == "after_places" and summary["draft_round"] == 3
        assert summary["meal_rejections"] == {"not_found": 1, "repeated_candidate": 2}
        assert summary["missing_slots"] == [{"day": 1, "dinner": 1}]
