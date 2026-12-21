"""API-AI-1 authentication, deadlines and two-stage summary response contract."""

import asyncio
import json
from copy import deepcopy
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from httpx import ASGITransport, AsyncClient

from app.main import app

# 테스트용 API Key
TEST_API_KEY = "test_internal_secret_key"

@pytest.fixture
def mock_env(mocker):
    # 환경 변수 및 설정을 모킹하여 인증 키를 설정
    mocker.patch("app.core.config.settings.INTERNAL_API_KEY", TEST_API_KEY)
    mocker.patch("app.core.config.settings.GEMINI_API_KEY", "offline-test-key")

@pytest.fixture
def valid_request_payload():
    payload = {
        "userId": "550e8400-e29b-41d4-a716-446655440000",
        "items": [
            {
                "sourceImageId": "img_001",
                "location": {
                    "country": "South Korea",
                    "city": "Seoul",
                    "region": "Mapo-gu",
                    "district": "Yeonnam-dong",
                    "placeName": "Gyeongui Line Forest Park",
                    "placeTypes": ["park", "landmark", "tourist_attraction"]
                },
                "timeContext": {
                    "capturedAt": "2026-07-18T15:30:00+09:00",
                    "dayOfWeek": "sat",
                    "isWeekend": True,
                    "timeBucket": "afternoon",
                    "season": "summer"
                }
            },
            {
                "sourceImageId": "img_002",
                "location": {
                    "country": "South Korea",
                    "city": "Gangneung",
                    "region": "Anmok Beach",
                    "district": "Gyeonso-dong",
                    "placeName": "Anmok Coffee Street",
                    "placeTypes": ["cafe", "beach", "food"]
                },
                "timeContext": {
                    "capturedAt": "2026-07-19T10:00:00+09:00",
                    "dayOfWeek": "sun",
                    "isWeekend": True,
                    "timeBucket": "morning",
                    "season": "summer"
                }
            }
        ]
    }
    for day, weekday in [(20, 'mon'), (21, 'tue')]:
        item = deepcopy(payload['items'][1])
        item['sourceImageId'] = f'cafe-{day}'
        item['location']['placeTypes'] = ['cafe', 'food']
        item['timeContext'].update(capturedAt=f'2026-07-{day}T10:00:00+09:00',
                                   dayOfWeek=weekday, isWeekend=False)
        payload['items'].append(item)
    for kind, template, days in [('park', 0, [(20, 'mon'), (21, 'tue')]),
                                 ('museum', 0, [(19, 'sun'), (20, 'mon'), (21, 'tue')])]:
        for day, weekday in days:
            item = deepcopy(payload['items'][template])
            item['sourceImageId'] = f'{kind}-{day}'
            item['location'].update(placeTypes=[kind], placeName=f'Mock {kind}')
            item['timeContext'].update(capturedAt=f'2026-07-{day}T10:00:00+09:00',
                                       dayOfWeek=weekday, isWeekend=weekday in {'sat', 'sun'})
            payload['items'].append(item)
    return payload

@pytest.mark.asyncio
async def test_behavior_analysis_success(mocker, mock_env, valid_request_payload, caplog):
    caplog.set_level('INFO')
    from tests.test_behavior_evidence import full_profile
    from tests.test_taste_summary import mock_summary_model

    summary_call = mock_summary_model(mocker)
    chain = AsyncMock()
    chain.return_value = full_profile()
    mocker.patch("app.services.behavior_service.generate_taste_profile", chain)

    # 2. httpx AsyncClient를 이용해 비동기 API 엔드포인트 호출 (SSE 통신)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        headers = {"X-Internal-Api-Key": TEST_API_KEY}
        response = await client.post(
            "/internal/ai/taste-profile/analysis",
            json=valid_request_payload,
            headers=headers
        )

        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]

        # SSE 스트림 파싱 및 검증
        events = []
        async for line in response.aiter_lines():
            if line.startswith("event:"):
                event_type = line.split("event:")[1].strip()
                events.append({"event": event_type})
            elif line.startswith("data:"):
                data_content = json.loads(line.split("data:")[1].strip())
                events[-1]["data"] = data_content

        assert [event["event"] for event in events] == ["progress", "progress", "complete"]
        assert events[0]["event"] == "progress"
        assert events[0]["data"]["step"] == "ANALYZING_PREFERENCE"
        assert events[1]["data"] == {"step": "GENERATING_SUMMARY", "message": "사용자 취향 정보를 요약합니다."}
        
        assert events[-1]["event"] == "complete"
        complete_data = events[-1]["data"]
        assert "tasteProfile" in complete_data
        
        profile = complete_data["tasteProfile"]
        assert profile["travelPurpose"]["relaxation"] == 3
        assert profile["travelPaceDensity"] == "balanced"
        assert profile["spendingTendency"] == "moderate"
        assert profile["companionType"] == "solo"  # Compatibility default, not observed companion.
        assert "warm_region" not in profile["seasonalEnvironmentPreference"]
        assert set(complete_data) == {"tasteProfile", "summary"}
        assert set(complete_data["summary"]) == {"intro", "hashtags", "types", "recommendCity"}
        assert set(complete_data["summary"]["recommendCity"]) == {"countryName", "cityName", "reason"}
        assert len(complete_data["summary"]["hashtags"]) == 3
        summary_call.assert_awaited_once()
        chain.assert_awaited_once()
        assert profile["seasonalEnvironmentPreference"] == ["summer_resort"]
        record, = [r for r in caplog.records if getattr(r, 'event', None) == 'request_completed']
        assert record.outcome == 'success'
        assert record.request_id == response.headers['x-request-id']

@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_payload", [
    {"userId": "invalid-uuid-format", "items": []},
    {"userId": "550e8400-e29b-41d4-a716-446655440000", "items": [{"sourceImageId": "photo"}]},
], ids=["invalid-user-id", "missing-location-and-time"])
async def test_behavior_analysis_invalid_format(mock_env: None, invalid_payload: dict) -> None:
    """The BE must distinguish malformed input from an insufficient valid sample."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        headers = {"X-Internal-Api-Key": TEST_API_KEY}
        response = await client.post(
            "/internal/ai/taste-profile/analysis",
            json=invalid_payload,
            headers=headers
        )
        assert response.status_code == 400
        assert response.json() == {
            "status": 400,
            "message": "전처리 메타데이터 형식이 올바르지 않습니다.",
            "data": None,
        }

@pytest.mark.asyncio
async def test_behavior_analysis_unauthorized(valid_request_payload):
    # 잘못된 API Key로 인한 인증 실패 테스트
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        headers = {"X-Internal-Api-Key": "wrong_key_123"}
        response = await client.post(
            "/internal/ai/taste-profile/analysis",
            json=valid_request_payload,
            headers=headers
        )
        assert response.status_code == 401
        assert response.json()["message"] == "내부 인증 실패"


@pytest.mark.asyncio
@pytest.mark.parametrize('key', ['', '   '])
@pytest.mark.parametrize('endpoint', ['analysis', 'behavior'])
@pytest.mark.parametrize('setting', ['GEMINI_API_KEY', 'ABTO_CALLING_KEY'])
async def test_missing_calling_key_rejected_before_streaming(mocker, mock_env, valid_request_payload, key, endpoint, setting):
    mocker.patch(f'app.core.config.settings.{setting}', key)
    generate = mocker.patch('app.services.behavior_service.generate_taste_profile', new_callable=AsyncMock)
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
        response = await client.post(f'/internal/ai/taste-profile/{endpoint}', json=valid_request_payload,
                                     headers={'X-Internal-Api-Key': TEST_API_KEY})
    assert response.status_code == 500
    assert response.headers['content-type'] == 'application/json'
    assert response.json() == {'status': 500, 'message': 'AI 취향 분석 설정을 확인할 수 없습니다.', 'data': None}
    generate.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("body_language,header_language,expected", [
    (None, "ja-JP", "ko"), ("en_US", "ko", "ko"), (None, "*", "ko"),
])
async def test_summary_uses_korean_for_legacy_body_and_header_languages(mocker, mock_env, valid_request_payload, body_language, header_language, expected):
    from tests.test_behavior_evidence import full_profile, sse_events
    from tests.test_taste_summary import mock_summary_model

    mocker.patch("app.services.behavior_service.generate_taste_profile", new_callable=AsyncMock, return_value=full_profile())
    summary = mock_summary_model(mocker)
    if body_language is not None:
        valid_request_payload["language"] = body_language
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/internal/ai/taste-profile/analysis", json=valid_request_payload,
                                     headers={"X-Internal-Api-Key": TEST_API_KEY, "Accept-Language": header_language})
    assert sse_events(response)[-1][0] == "complete"
    assert json.loads(summary.call_args.args[0])["language"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["provider", "schema", "timeout"])
async def test_summary_failure_never_returns_partial_complete_or_reanalyzes(mocker, mock_env, valid_request_payload, failure, stdout_logs):
    from tests.test_behavior_evidence import full_profile, sse_events

    analysis = mocker.patch("app.services.behavior_service.generate_taste_profile", new_callable=AsyncMock, return_value=full_profile())
    cleaned_up = asyncio.Event()
    timeouts: list[asyncio.Timeout] = []

    def track_timeout(deadline: float) -> asyncio.Timeout:
        scope = asyncio.timeout_at(deadline)
        timeouts.append(scope)
        return scope

    async def fail_summary(*_args, **_kwargs):
        if failure == "provider":
            raise RuntimeError("private summary error")
        if failure == "schema":
            return {"intro": "missing required fields"}
        # Expire the real deadline only after summary inference has started.
        # A short wall-clock budget can expire during profile analysis on CI.
        timeouts[-1].reschedule(asyncio.get_running_loop().time())
        try:
            await asyncio.Event().wait()
        finally:
            cleaned_up.set()

    summary = mocker.patch("app.services.behavior_service.generate_taste_summary", side_effect=fail_summary)
    if failure == "timeout":
        service_asyncio = mocker.patch("app.services.behavior_service.asyncio", wraps=asyncio)
        service_asyncio.timeout_at.side_effect = track_timeout
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await asyncio.wait_for(client.post("/internal/ai/taste-profile/analysis", json=valid_request_payload,
                                     headers={"X-Internal-Api-Key": TEST_API_KEY}), timeout=2)
    events = sse_events(response)
    assert [kind for kind, _ in events] == ["progress", "progress", "error"]
    assert events[1][1]["step"] == "GENERATING_SUMMARY"
    assert events[-1][1]["status"] == 500
    assert "private summary error" not in response.text
    assert "missing required fields" not in response.text
    logs = [json.loads(line) for line in stdout_logs.getvalue().splitlines()]
    entry, = [item for item in logs if item.get("event") == "request_completed"]
    assert entry["operation"] == "taste_analysis" and entry["stage"] == "generate_summary"
    assert entry["status_code"] == 200 and entry["error_status"] == 500
    assert entry["failure_code"] == {"provider": "RuntimeError", "schema": "ValidationError", "timeout": "TimeoutError"}[failure]
    assert "private summary error" not in stdout_logs.getvalue()
    assert "missing required fields" not in stdout_logs.getvalue()
    analysis.assert_awaited_once()
    summary.assert_awaited_once()
    if failure == "timeout":
        assert len(timeouts) == 2
        assert not timeouts[0].expired() and timeouts[1].expired()
        assert service_asyncio.timeout_at.call_args_list[0] == service_asyncio.timeout_at.call_args_list[1]
        assert cleaned_up.is_set()


@pytest.mark.asyncio
async def test_summary_cancellation_propagates_and_releases_inference(mocker, mock_env, valid_request_payload):
    from app.schemas.behavior import BehaviorAnalysisRequest
    from app.services.behavior_service import analyze_behavior_stream
    from tests.test_behavior_evidence import full_profile

    entered, cleaned_up = asyncio.Event(), asyncio.Event()
    analysis = mocker.patch("app.services.behavior_service.generate_taste_profile", new_callable=AsyncMock, return_value=full_profile())

    async def blocked_summary(*_args, **_kwargs):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned_up.set()

    mocker.patch("app.services.behavior_service.generate_taste_summary", side_effect=blocked_summary)
    stream = analyze_behavior_stream(BehaviorAnalysisRequest.model_validate(valid_request_payload))
    assert (await anext(stream))["data"]["step"] == "ANALYZING_PREFERENCE"
    assert (await anext(stream))["data"]["step"] == "GENERATING_SUMMARY"
    task = asyncio.create_task(anext(stream))
    await asyncio.wait_for(entered.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleaned_up.is_set()
    analysis.assert_awaited_once()
    with pytest.raises(StopAsyncIteration):
        await anext(stream)


@pytest.mark.asyncio
async def test_analysis_deadline_cancels_inference_and_emits_only_error(mocker, mock_env, valid_request_payload):
    from tests.test_behavior_evidence import sse_events

    cancelled = asyncio.Event()

    async def blocked_analysis(_, **_kwargs):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    generate = mocker.patch('app.services.behavior_service.generate_taste_profile', side_effect=blocked_analysis)
    mocker.patch('app.core.config.settings.TASTE_ANALYSIS_TIMEOUT_SECONDS', 0.02)
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
        response = await asyncio.wait_for(client.post('/internal/ai/taste-profile/analysis',
            json=valid_request_payload, headers={'X-Internal-Api-Key': TEST_API_KEY}), timeout=2)
    events = sse_events(response)
    assert response.status_code == 200
    assert [kind for kind, _ in events] == ['progress', 'error']
    assert events[-1][1] == {'status': 500, 'message': '취향 분석 시간이 초과되었습니다. 잠시 후 다시 시도해 주세요.'}
    assert cancelled.is_set()
    generate.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize('error', [RuntimeError('private-provider-detail'),
                                  HTTPException(status_code=500, detail='private-provider-detail')])
async def test_stream_boundary_hides_unexpected_error_details(mocker, mock_env, valid_request_payload, error, caplog):
    from tests.test_behavior_evidence import sse_events

    async def broken_stream(_):
        yield {'event': 'progress', 'data': {'step': 'ANALYZING_PREFERENCE'}}
        raise error

    mocker.patch('app.api.taste_profile.analyze_behavior_stream', broken_stream)
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
        response = await client.post('/internal/ai/taste-profile/analysis', json=valid_request_payload,
                                     headers={'X-Internal-Api-Key': TEST_API_KEY})
    assert [kind for kind, _ in sse_events(response)] == ['progress', 'error']
    assert 'private-provider-detail' not in response.text
    record, = [r for r in caplog.records if getattr(r, 'event', None) == 'request_completed']
    assert record.outcome == 'failure' and record.status_code == 200
    assert 'private-provider-detail' not in record.failure_reason
    assert record.operation == 'taste_analysis'
    assert record.exc_info[1] is error


@pytest.mark.asyncio
async def test_analysis_cancellation_is_not_converted_to_error(mocker, mock_env, valid_request_payload):
    from app.schemas.behavior import BehaviorAnalysisRequest
    from app.services.behavior_service import analyze_behavior_stream

    entered = asyncio.Event()
    cleaned_up = asyncio.Event()

    async def blocked_analysis(_, **_kwargs):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned_up.set()

    mocker.patch('app.services.behavior_service.generate_taste_profile', side_effect=blocked_analysis)
    stream = analyze_behavior_stream(BehaviorAnalysisRequest.model_validate(valid_request_payload))
    assert (await anext(stream))['event'] == 'progress'
    task = asyncio.create_task(anext(stream))
    await asyncio.wait_for(entered.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleaned_up.is_set()
    with pytest.raises(StopAsyncIteration):
        await anext(stream)


@pytest.mark.asyncio
@pytest.mark.parametrize('timeout', [0., -1., float('nan'), float('inf')])
async def test_invalid_deadline_rejected_before_streaming(mocker, mock_env, valid_request_payload, timeout):
    mocker.patch('app.core.config.settings.TASTE_ANALYSIS_TIMEOUT_SECONDS', timeout)
    generate = mocker.patch('app.services.behavior_service.generate_taste_profile', new_callable=AsyncMock)
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
        response = await client.post('/internal/ai/taste-profile/analysis', json=valid_request_payload,
                                     headers={'X-Internal-Api-Key': TEST_API_KEY})
    assert response.status_code == 500
    assert response.headers['content-type'] == 'application/json'
    generate.assert_not_awaited()
