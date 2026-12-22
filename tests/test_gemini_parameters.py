"""Verify Gemini-through-ABTO requests using real LangChain and offline transports."""

import asyncio
import json
import re
import runpy
from uuid import UUID

import httpx
import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import RunnableLambda
from openai import APIStatusError
from pydantic import ValidationError

from app.agent import course_drafting, taste_profile_chains
from app.agent.course_area_plan import DayAreaPlan
from app.core.config import settings
from app.core.llm import get_abto
from app.schemas.course import CourseRequestSchema
from app.schemas.taste_profile import TasteProfileAnalysisOutput
from app.schemas.taste_summary import TasteSummaryDraft

USER_ID = UUID('550e8400-e29b-41d4-a716-446655440000')
FEATURES = {'taste': 'taste.profile.analysis', 'summary': 'taste.profile.analysis', 'candidates': 'course.candidates.generate'}


def output_for(operation):
    if operation == 'summary':
        return {
            'intro': '카페와 디저트를 즐기는 여행자예요.', 'hashtags': ['#카페', '#디저트', '#여행'],
            'types': [{'typeCode': code, 'typeName': code} for code in ('CAFE_DESSERT', 'CULTURE', 'SHOPPING')],
            'recommendCity': {'countryName': '대한민국', 'cityName': '서울', 'reason': '카페에 대한 관심을 바탕으로 제안해요.'},
        }
    if operation == 'candidates':
        return {'title': '서울 여행', 'days': [
            {'candidates': [{'name': '국립중앙박물관', 'category': 'CULTURE'}, {'name': '서울숲', 'category': 'NATURE'}]},
        ]}
    output = {
        name: dict.fromkeys(TasteProfileAnalysisOutput.model_fields[name].annotation.model_fields, 3)
        for name in ('travelPurpose', 'preferredLocationType', 'activityPreference', 'foodPreference')
    }
    output.update(travelPaceDensity='balanced', spendingTendency='moderate',
                  companionType='solo', seasonalEnvironmentPreference=['warm_region'])
    return output


def completion(output):
    return httpx.Response(200, headers={'x-abto-request-id': 'offline-request'}, json={
        'id': 'chatcmpl-offline', 'object': 'chat.completion', 'created': 0,
        'model': 'offline-model',
        'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': json.dumps(output)}, 'finish_reason': 'stop'}],
        'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15},
    })


async def invoke(operation, user_id=USER_ID):
    if operation == 'taste':
        return await taste_profile_chains.generate_taste_profile('{}', user_id=user_id)
    if operation == 'summary':
        return await taste_profile_chains.generate_taste_summary('{}', user_id=user_id)
    request = CourseRequestSchema.model_validate({
        'userId': str(user_id), 'language': 'en-US', 'mbti': 'INTJ',
        'tripCondition': {'destinationCountry': '대한민국', 'destinationCity': '서울',
                          'startDate': '2026-10-17', 'totalDays': 1, 'budget': 900000},
    })
    return await course_drafting._draft_day_candidates(request, day_index=0, seed='offline')


@pytest.fixture
def offline_wire(mocker):
    """Keep SDK-owned clients and auth injection real; replace only network I/O."""
    clients = []
    abto = get_abto()
    for method in ('openai_options', 'async_openai_options'):
        original = getattr(abto, method)
        def record(*args, _original=original, **kwargs):
            options = _original(*args, **kwargs)
            clients.append(options['http_client'])
            return options
        mocker.patch.object(abto, method, side_effect=record)

    def install(respond):
        mocker.patch('httpx._client.HTTPTransport', side_effect=lambda **kwargs: httpx.MockTransport(
            lambda request: pytest.fail('Async model invocation must not perform sync I/O'),
        ))
        mocker.patch('httpx._client.AsyncHTTPTransport', side_effect=lambda **kwargs: httpx.MockTransport(respond))
        return clients
    return install


def test_default_gemini_model_and_thinking_level(monkeypatch, mocker):
    mocker.patch('dotenv.load_dotenv')
    monkeypatch.delenv('GEMINI_MODEL_NAME', raising=False)
    monkeypatch.delenv('GEMINI_THINKING_LEVEL', raising=False)
    defaults = runpy.run_path('app/core/config.py')['settings']
    assert defaults.GEMINI_MODEL_NAME == 'gemini-4-hydrogen'
    assert defaults.GEMINI_THINKING_LEVEL == 'low'


@pytest.mark.asyncio
@pytest.mark.parametrize('operation', ['taste', 'summary', 'candidates'])
async def test_gemini_gateway_request_preserves_schema_parameters_and_identity(operation, offline_wire):
    requests = []
    def respond(request):
        requests.append(request)
        return completion(output_for(operation))
    clients = offline_wire(respond)
    result = await invoke(operation)
    output_schema = {'taste': TasteProfileAnalysisOutput, 'summary': TasteSummaryDraft, 'candidates': course_drafting.CourseDraft}[operation]
    assert result.model_dump() == output_schema.model_validate(output_for(operation)).model_dump()
    assert len(requests) == 1
    request = requests[0]
    assert str(request.url) == 'https://gateway.abto.app/v1/chat/completions'
    assert request.headers['authorization'] == 'Bearer ck-abto-offline'
    assert request.headers['x-abto-key-gemini'] == 'offline-gemini-key'
    assert 'x-abto-key-openai' not in request.headers
    assert request.headers['x-abto-device-id'] == str(USER_ID)
    assert request.headers['x-abto-feature-id'] == FEATURES[operation]
    assert request.extensions['timeout']['read'] == 60.
    body = json.loads(request.content)
    assert body['model'] == settings.GEMINI_MODEL_NAME
    assert body['reasoning_effort'] == 'low'
    assert body['stream'] is False
    assert body['response_format']['type'] == 'json_schema'
    assert body['response_format']['json_schema']['schema']['properties']
    if operation == 'summary':
        assert '항상 한국어로 작성하세요' in body['messages'][0]['content']
        summary_schema = body['response_format']['json_schema']['schema']
        assert summary_schema['properties']['hashtags']['minItems'] == 3
        assert summary_schema['properties']['hashtags']['maxItems'] == 4
        tag_schema = summary_schema['properties']['hashtags']['items']
        assert tag_schema['minLength'] == 2 and tag_schema['maxLength'] == 5
        assert re.fullmatch(tag_schema['pattern'], '#미식탐방')
        assert not re.fullmatch(tag_schema['pattern'], '#미식탐방 shopping')
        assert not re.fullmatch(tag_schema['pattern'], '#문화 산책')
        assert not re.fullmatch(tag_schema['pattern'], '#카페/디저트')
        assert '공백·줄바꿈·영문' in body['messages'][0]['content']
        assert summary_schema['properties']['types']['minItems'] == 3
        assert summary_schema['properties']['types']['maxItems'] == 3
        assert 'score' not in summary_schema['$defs']['SummaryTypeCopy']['properties']
        assert 'lowName' not in summary_schema['$defs']['SummaryTypeCopy']['properties']
        city_schema = summary_schema['$defs']['CityRecommendation']
        assert set(city_schema['required']) == {'countryName', 'cityName', 'reason'}
        assert set(city_schema['properties']) == {'countryName', 'cityName', 'reason'}
        assert all('enum' not in field for field in city_schema['properties'].values())
        assert city_schema['properties']['reason']['maxLength'] == 60
        assert '최대 60자의 한 문장' in body['messages'][0]['content']
        assert '줄바꿈 없이 작성하세요' in body['messages'][0]['content']
    assert not {'temperature', 'top_p', 'top_k', 'candidate_count', 'generation_config', 'thinking_budget',
                'parallel_tool_calls', 'tools', 'stream_options', 'metadata', 'store'} & body.keys()
    allowed = {'model', 'messages', 'stream', 'response_format', 'max_completion_tokens', 'reasoning_effort'}
    assert set(body) <= allowed
    if operation == 'candidates':
        assert body['max_completion_tokens'] == 5000
        response_schema = body['response_format']['json_schema']
        assert response_schema['name'] == 'CourseDraft'
        assert response_schema['strict'] is False
        candidate_schema = response_schema['schema']
        assert not re.search(
            r'"(?:minItems|maxItems|minLength|maxLength|minimum|maximum|exclusiveMinimum|exclusiveMaximum|pattern)"\s*:',
            json.dumps(candidate_schema),
        )
        assert 'reason' not in candidate_schema['properties']
        proposal = candidate_schema['$defs']['Candidate']
        assert set(proposal['properties']) == {
            'name', 'display_name', 'category', 'stay_minutes', 'cost', 'meal', 'meal_menu',
        }
        assert 'category' in proposal['required']
        assert 'meal_menu' not in proposal['required']
        assert 'invalid_meal_counts' not in json.dumps(candidate_schema)
        codes = {'FOOD', 'CAFE', 'SPOT', 'CULTURE', 'NATURE', 'ACTIVITY', 'NIGHTLIFE'}
        assert set(proposal['properties']['category']['enum']) == codes
        assert proposal['properties']['display_name']['type'] == 'string'
        messages = ' '.join(message['content'] for message in body['messages'])
        assert all(code in messages for code in codes)
        assert '11~12개' in messages and '점심 3곳, 저녁 3곳' in messages
        assert 'meal_menu' in messages and '다이닝 카페' in messages
        assert not any(field in messages for field in ('planned_area', 'budget_tier', 'experiences', 'english_name'))
        assert 'reason은 25자' not in messages and '코드에서 재구성' not in messages
        assert 'reason이나 memo를 작성하지 마세요' in messages
        assert 'language: ko' in messages and 'language: en-US' not in messages
        assert '제목, 태그는 항상 한국어로 작성하세요' in messages
        assert 'anchor_candidates' not in candidate_schema['properties']
        assert 'anchor_candidates' in candidate_schema['$defs']['DraftDay']['properties']
        assert 'travel_estimate' in candidate_schema['$defs']['DraftDay']['properties']
        assert set(candidate_schema['$defs']['DayTravelEstimate']['properties']) == {
            'arrival_transport', 'departure_transport', 'lodging_cost',
        }
        assert set(candidate_schema['$defs']['TransportEstimate']['properties']) == {'mode', 'cost_krw'}
        anchor_schema = candidate_schema['$defs']['AnchorCandidates']
        assert set(anchor_schema['properties']) == {'arrival_airports', 'departure_airports', 'lodgings'}
        assert set(candidate_schema['$defs']['AirportCandidate']['properties']) == {
            'name', 'display_name', 'iata_code',
        }
        assert set(candidate_schema['$defs']['NamedLodgingCandidate']['properties']) == {
            'name', 'display_name',
        }
        for kind in ('Candidate', 'AirportCandidate', 'NamedLodgingCandidate'):
            assert {'name', 'display_name'} <= set(candidate_schema['$defs'][kind]['required'])
    else:
        assert 'max_completion_tokens' not in body
    assert get_abto().get_headers() == {}
    assert len(clients) == 2 and all(client.is_closed for client in clients)


@pytest.mark.asyncio
async def test_anchors_estimated_costs_and_shared_plan_use_the_existing_wire_request(offline_wire, mocker):
    requests = []
    output = output_for('candidates')
    output['days'][0]['candidates'][0] = {
        'name': '東京国立博物館',
        'display_name': '도쿄 국립박물관', 'category': 'CULTURE',
    }
    output['days'][0]['anchor_candidates'] = {
        'arrival_airports': [{'name': '羽田空港',
                              'display_name': '하네다 공항', 'iata_code': 'HND'}],
        'lodgings': [{'name': '東京ホテル', 'display_name': '도쿄 호텔'}],
    }
    output['days'][0]['travel_estimate'] = {
        'arrival_transport': {'mode': 'air', 'cost_krw': 259_000}, 'lodging_cost': 97_000,
    }
    mocker.patch.object(settings, 'MYREALTRIP_ADULTS', 2)

    def respond(request):
        requests.append(request)
        return completion(output)

    clients = offline_wire(respond)
    request = CourseRequestSchema.model_validate({
        'userId': str(USER_ID), 'language': 'ko', 'mbti': 'INTJ',
        'tripCondition': {'destinationCountry': '일본', 'destinationCity': '도쿄',
                          'startDate': '2026-10-17', 'totalDays': 3, 'budget': 900000},
    })
    result = await course_drafting._draft_day_candidates(
        request, day_index=0, seed='offline',
        generate_arrival_airports=True, generate_lodgings=True,
        estimate_arrival_transport=True, estimate_lodging=True,
        area_plan=tuple(DayAreaPlan(base_city='도쿄', neighborhood=name) for name in ('우에노', '아사쿠사', '긴자')),
    )
    assert len(requests) == 1
    body = json.loads(requests[0].content)
    prompt = '\n'.join(message['content'] for message in body['messages'])
    assert 'arrival_airports는 항공 이동일 때 첫날 여행지 도착 공항 1~2개' in prompt
    assert 'departure_airports는 빈 배열' in prompt
    assert 'lodgings는 이번 일차 저녁 이후에 숙박할 개별 숙소 1~2개' in prompt
    assert 'days[0].travel_estimate에서 작성할 항목: arrival_transport, lodging_cost.' in prompt
    assert '편도 이동비는 성인 2명 합계, 숙박비는 객실 1개 1박' in prompt
    assert '이번 일차 거점 도시 / 방문 동네: 도쿄 / 우에노' in prompt
    shared_plan = prompt.split('전체 날짜 공통 거점 계획: ', 1)[1].splitlines()[0]
    assert json.loads(shared_plan) == [
        {'day': index, 'base_city': '도쿄', 'neighborhood': name}
        for index, name in enumerate(('우에노', '아사쿠사', '긴자'), start=1)
    ]
    assert '900000' in prompt
    assert '관광·식사 후보와 최소 방문 기준을 그대로 확보' in prompt
    assert 'display_name' in prompt
    assert result.days[0].candidates[0].name == '東京国立博物館'
    assert result.days[0].candidates[0].display_name == '도쿄 국립박물관'
    anchors = result.days[0].anchor_candidates
    assert anchors.arrival_airports[0].iata_code == 'HND'
    assert anchors.arrival_airports[0].display_name == '하네다 공항'
    assert anchors.lodgings[0].display_name == '도쿄 호텔'
    costs = result.days[0].travel_estimate
    assert costs.arrival_transport is not None and costs.arrival_transport.mode == 'air'
    assert costs.arrival_transport.cost_krw == 259_000
    assert costs.departure_transport is None and costs.lodging_cost == 97_000
    assert body['max_completion_tokens'] == 5000
    assert all(client.is_closed for client in clients)


@pytest.mark.asyncio
@pytest.mark.parametrize('operation', ['taste', 'summary', 'candidates'])
@pytest.mark.parametrize('outcome', ['failure', 'cancellation'])
async def test_gateway_failure_has_no_direct_fallback_and_closes_clients(operation, outcome, offline_wire):
    entered = asyncio.Event()
    requests = []
    async def respond(request):
        requests.append(request)
        entered.set()
        if outcome == 'cancellation':
            await asyncio.Event().wait()
        return httpx.Response(503, headers={'x-abto-error-source': 'gateway'}, json={
            'error': {'message': 'offline gateway failure', 'type': 'server_error'},
        })
    clients = offline_wire(respond)
    task = asyncio.create_task(invoke(operation))
    await asyncio.wait_for(entered.wait(), timeout=2)
    if outcome == 'cancellation':
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        with pytest.raises(APIStatusError) as raised:
            await asyncio.wait_for(task, timeout=2)
        assert raised.value.status_code == 503
        # Application error logs use the message; raw HTTP headers are not logged.
        assert 'ck-abto-offline' not in str(raised.value)
        assert 'offline-gemini-key' not in str(raised.value)
    assert len(requests) == 1
    assert len(clients) == 2 and all(client.is_closed for client in clients)
    assert get_abto().get_headers() == {}


@pytest.mark.asyncio
async def test_invalid_daily_output_closes_clients(offline_wire):
    clients = offline_wire(lambda _: completion({'title': '후보', 'days': []}))
    with pytest.raises(OutputParserException, match='assigned day'):
        await invoke('candidates')
    assert all(client.is_closed for client in clients)


@pytest.mark.asyncio
async def test_daily_candidate_limit_is_checked_after_receiving_the_model_response(offline_wire):
    output = output_for('candidates')
    output['days'][0]['candidates'] = [{'name': f'장소 {index}', 'category': 'SPOT'} for index in range(13)]
    clients = offline_wire(lambda _: completion(output))

    with pytest.raises(ValidationError) as caught:
        await invoke('candidates')

    error, = caught.value.errors()
    assert (error['loc'], error['type']) == (('days', 0, 'candidates'), 'too_long')
    assert all(client.is_closed for client in clients)


@pytest.mark.asyncio
async def test_invalid_visits_do_not_discard_valid_siblings_or_turn_into_spots(offline_wire):
    output = output_for('candidates')
    output['days'][0]['candidates'].extend([
        {'name': '구 분류', 'category': 'museum'},
        {'name': '공항', 'category': 'AIRPORT'},
        {'name': '숙소', 'category': 'LODGING'},
        {'name': '분류 누락'},
        {'name': '   ', 'category': 'CULTURE', 'display_name': '검색명 누락'},
        {'name': '잘못된 식사', 'category': 'CAFE', 'meal': 'lunch'},
        {'name': '저녁', 'category': 'FOOD', 'meal': 'dinner'},
    ])
    offline_wire(lambda _: completion(output))
    result = await invoke('candidates')
    assert [candidate.name for candidate in result.days[0].candidates] == ['국립중앙박물관', '서울숲', '저녁']
    assert result.days[0].invalid_meal_counts == {'lunch': 1}


@pytest.mark.asyncio
async def test_full_day_includes_meal_cafes_without_disclosing_internal_diagnostics(offline_wire):
    candidates = [{'name': f'명소 {index}', 'category': 'SPOT'} for index in range(5)]
    for meal, menu in [('lunch', '팔라펠 피타'), ('dinner', '토마토 파스타')]:
        candidates.extend({'name': f'{meal} {index}', 'category': 'FOOD', 'meal': meal} for index in range(2))
        candidates.append({'name': f'{meal} 카페', 'category': 'CAFE', 'meal': meal, 'meal_menu': menu})
    candidates.append({'name': '일반 카페', 'category': 'CAFE'})
    offline_wire(lambda _: completion({'title': '식사', 'days': [{'candidates': candidates}]}))
    day, = (await invoke('candidates')).days
    assert len(day.candidates) == 12
    assert [item.meal for item in day.candidates if item.category == 'CAFE'] == ['lunch', 'dinner', 'none']
    assert day.invalid_meal_counts == {}


def test_invalid_cafe_menu_counts_exclude_unrelated_failures_and_model_supplied_diagnostics():
    day = course_drafting.DraftDay.model_validate({
        'candidates': [
            {'name': '조식', 'category': 'CAFE', 'meal': 'breakfast'},
            {'name': '커피', 'category': 'CAFE', 'meal': 'lunch', 'meal_menu': '아이스 아메리카노'},
            {'name': '디저트', 'category': 'CAFE', 'meal': 'dinner', 'meal_menu': '딸기 케이크'},
            {'name': '부적합', 'category': 'SPOT', 'meal': 'dinner'},
            {'name': ' ', 'category': 'FOOD', 'meal': 'dinner'},
        ],
        'invalid_meal_counts': {'lunch': 999},
    })
    assert [item.name for item in day.candidates] == ['조식']
    assert day.invalid_meal_counts == {'lunch': 1, 'dinner': 2}
    assert 'invalid_meal_counts' not in day.model_dump_json()


def test_cafe_main_dishes_survive_filtering_drinks_desserts_and_generic_claims():
    dishes = ['브런치 팬케이크', '커피 소스 스테이크', '팔라펠']
    unsuitable = [
        '아이스티', '카푸치노', '식사 가능', '딸기 타르트',
        '수제 레모네이드', '밀크티', '과일 파르페', '에이드', '저녁 식사 메뉴 제공',
    ]
    day = course_drafting.DraftDay.model_validate({'candidates': [
        {'name': f'카페 {index}', 'category': 'CAFE', 'meal': 'lunch' if index == 0 else 'dinner', 'meal_menu': menu}
        for index, menu in enumerate(dishes + unsuitable)
    ]})
    assert [candidate.meal_menu for candidate in day.candidates] == dishes
    assert day.invalid_meal_counts == {'dinner': len(unsuitable)}


@pytest.mark.asyncio
async def test_invalid_optional_costs_do_not_invalidate_daily_candidates(offline_wire):
    output = output_for('candidates')
    output['days'][0]['travel_estimate'] = {
        'arrival_transport': {'mode': 'air', 'cost_krw': 2**53},
        'departure_transport': {'mode': 'ground', 'cost_krw': 67_000},
        'lodging_cost': -1,
    }
    clients = offline_wire(lambda _: completion(output))

    result = await invoke('candidates')

    day, = result.days
    assert [candidate.name for candidate in day.candidates] == ['국립중앙박물관', '서울숲']
    assert day.travel_estimate.arrival_transport.cost_krw is None
    assert day.travel_estimate.departure_transport.cost_krw == 67_000
    assert day.travel_estimate.lodging_cost is None
    assert all(client.is_closed for client in clients)


@pytest.mark.asyncio
@pytest.mark.parametrize('key', ['GEMINI_API_KEY', 'ABTO_CALLING_KEY'])
@pytest.mark.parametrize('operation', ['taste', 'summary', 'candidates'])
async def test_missing_credentials_create_no_model(operation, key, mocker):
    mocker.patch.object(settings, key, '')
    module = taste_profile_chains if operation in {'taste', 'summary'} else course_drafting
    constructor = mocker.patch.object(module, 'ChatOpenAI')
    with pytest.raises(ValueError, match='credentials'):
        await invoke(operation)
    constructor.assert_not_called()


@pytest.mark.asyncio
async def test_parallel_features_share_model_but_keep_user_context_isolated(offline_wire, mocker):
    mocker.patch.object(settings, 'GEMINI_MODEL_NAME', 'offline-shared-model')
    requests = []
    ready = asyncio.Event()
    async def respond(request):
        requests.append(request)
        if len(requests) == 2:
            ready.set()
        await ready.wait()
        kind = 'taste' if request.headers['x-abto-feature-id'] == FEATURES['taste'] else 'candidates'
        return completion(output_for(kind))
    clients = offline_wire(respond)
    second_id = UUID('660e8400-e29b-41d4-a716-446655440001')
    await asyncio.wait_for(asyncio.gather(invoke('taste'), invoke('candidates', second_id)), timeout=3)
    assert {
        (request.headers['x-abto-feature-id'], request.headers['x-abto-device-id'], json.loads(request.content)['model'])
        for request in requests
    } == {
        (FEATURES['taste'], str(USER_ID), 'offline-shared-model'),
        (FEATURES['candidates'], str(second_id), 'offline-shared-model'),
    }
    assert len(clients) == 4 and all(client.is_closed for client in clients)
    assert get_abto().get_headers() == {}


@pytest.mark.asyncio
async def test_langchain_callbacks_keep_metadata_and_hide_keys(offline_wire):
    starts, ends = [], []
    class Capture(BaseCallbackHandler):
        def on_chat_model_start(self, serialized, messages, **kwargs):
            starts.append((serialized, messages, kwargs))
        def on_llm_end(self, response, **kwargs):
            ends.append(response)
    offline_wire(lambda _: completion(output_for('taste')))
    async def run(_):
        return await invoke('taste')
    await RunnableLambda(run).ainvoke(
        {}, config={'callbacks': [Capture()], 'tags': ['existing-trace'], 'metadata': {'test_case': 'existing'}},
    )
    assert len(starts) == len(ends) == 1
    assert 'existing-trace' in starts[0][2]['tags']
    assert starts[0][2]['metadata']['test_case'] == 'existing'
    serialized = json.dumps(starts[0][0], default=str)
    assert 'ck-abto-offline' not in serialized and 'offline-gemini-key' not in serialized
    assert ends[0].generations[0][0].message.usage_metadata['total_tokens'] == 15


@pytest.mark.asyncio
@pytest.mark.parametrize('sparse', [False, True], ids=['repeated-interests', 'five-provisional-photos'])
async def test_analysis_then_summary_pipeline_over_real_sdk_wire(offline_wire, mocker, sparse):
    from httpx import ASGITransport, AsyncClient

    from app.main import app
    from tests.test_behavior_evidence import (
        full_profile,
        repeated_photos,
        request,
        sse_events,
    )
    from tests.test_taste_evidence_gate import minimum_observed_photos
    from tests.test_taste_summary import draft_for

    requests = []
    summary_contexts = []
    mocker.patch.object(settings, 'INTERNAL_API_KEY', 'offline-api-key')
    mocker.patch.object(settings, 'GOOGLE_MAPS_API_KEY', '')

    def respond(http_request):
        requests.append(http_request)
        body = json.loads(http_request.content)
        schema_name = body['response_format']['json_schema']['name']
        if schema_name == 'TasteProfileAnalysisOutput':
            assert len(requests) == 1
            return completion(full_profile(['warm_region']).model_dump())
        assert schema_name == 'TasteSummaryDraft'
        assert len(requests) == 2
        assert 'isProvisional' in body['messages'][0]['content']
        assert 'sourceScore=3' in body['messages'][0]['content']
        city_schema = body['response_format']['json_schema']['schema']['$defs']['CityRecommendation']['properties']
        assert set(city_schema) == {'countryName', 'cityName', 'reason'}
        assert all('enum' not in field for field in city_schema.values())
        context = body['messages'][-1]['content'].split('\n', 1)[1]
        summary_contexts.append(json.loads(context))
        draft = draft_for(context)
        for row, name in zip(draft.types, ('카페를 찾아서', '전시가 있는 하루', '상점 구경'), strict=True):
            row.typeName = name
        return completion(draft.model_dump())

    clients = offline_wire(respond)
    payload = request(minimum_observed_photos() if sparse else repeated_photos()).model_dump(mode='json')
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
        response = await client.post('/internal/ai/taste-profile/analysis', json=payload,
                                     headers={'X-Internal-Api-Key': 'offline-api-key'})
    events = sse_events(response)
    assert [kind for kind, _ in events] == ['progress', 'progress', 'complete']
    assert [payload['step'] for kind, payload in events if kind == 'progress'] == ['ANALYZING_PREFERENCE', 'GENERATING_SUMMARY']
    result = events[-1][1]
    assert set(result) == {'tasteProfile', 'summary'}
    assert result['tasteProfile']['companionType'] == 'solo'
    assert result['summary']['types'] == [{
        'typeCode': code, 'typeName': label,
        'lowName': '가끔', 'highName': '자주', 'score': 50 if sparse else 100,
    } for code, label in (
        ('CAFE_DESSERT', '카페를 찾아서'), ('CULTURE', '전시가 있는 하루'), ('SHOPPING', '상점 구경'),
    )]
    assert result['summary']['recommendCity']['countryName'] == '슬로베니아'
    assert result['summary']['recommendCity']['cityName'] == '류블랴나'
    assert 'cityCode' not in result['summary']['recommendCity']
    assert summary_contexts[0]['types'][0]['visitCount'] == (2 if sparse else 3)
    assert all(item['isProvisional'] is sparse for item in summary_contexts[0]['types'])
    assert all(item['confidence'] == ('low' if sparse else 'medium') for item in summary_contexts[0]['types'])
    assert 'isProvisional' not in json.dumps(result)
    assert 'confidence' not in json.dumps(result)
    assert 'cityCandidates' not in summary_contexts[0]
    assert {'CAFE_DESSERT', 'CULTURE', 'SHOPPING'} <= {
        interest['typeCode'] for interest in summary_contexts[0]['recommendationInterests']
    }
    serialized = json.dumps(summary_contexts)
    assert all(key not in serialized for key in ('companionType', 'warm_region', 'sourceImageId', 'capturedAt', 'placeName'))
    assert len(requests) == 2
    assert all(str(req.url) == 'https://gateway.abto.app/v1/chat/completions' for req in requests)
    assert all(req.headers['x-abto-feature-id'] == 'taste.profile.analysis' for req in requests)
    assert all(req.headers['x-abto-device-id'] == str(USER_ID) for req in requests)
    assert len(clients) == 4 and all(client.is_closed for client in clients)


@pytest.mark.asyncio
@pytest.mark.parametrize('tags', [
    ['#미식탐방 shopping', '#쇼핑투어', '#자연풍경'],
    ['#문화 산책', '#쇼핑투어', '#자연풍경'],
    ['#문화/예술', '#쇼핑투어', '#자연풍경'],
    ['#너무긴여행태그', '#쇼핑투어', '#자연풍경'],
    ['#여행기록', '#여행기록', '#자연풍경'],
    ['#여행기록'],
])
async def test_summary_hashtag_only_errors_use_safe_tags_without_another_llm_call(offline_wire, tags):
    requests = []
    output = output_for('summary')
    output['hashtags'] = tags
    def respond(request):
        requests.append(request)
        return completion(output)
    clients = offline_wire(respond)
    result = await invoke('summary')
    assert len(result.hashtags) == len(set(result.hashtags)) == 3
    assert set(result.hashtags) <= set(taste_profile_chains.SAFE_TRAVEL_HASHTAGS)
    assert result.intro == output['intro']
    assert [item.model_dump() for item in result.types] == output['types']
    assert result.recommendCity.model_dump() == output['recommendCity']
    assert len(requests) == 1
    assert all(client.is_closed for client in clients)


@pytest.mark.asyncio
@pytest.mark.parametrize('other_error', ['missing-intro', 'two-types', 'long-reason'])
async def test_hashtag_recovery_does_not_hide_other_invalid_summary_fields(offline_wire, other_error):
    requests = []
    output = output_for('summary')
    output['hashtags'] = ['#미식탐방 shopping', '#쇼핑투어', '#자연풍경']
    if other_error == 'missing-intro':
        del output['intro']
    elif other_error == 'two-types':
        output['types'] = output['types'][:2]
    else:
        output['recommendCity']['reason'] = '가' * 61
    def respond(request):
        requests.append(request)
        return completion(output)
    clients = offline_wire(respond)
    with pytest.raises(ValidationError):
        await invoke('summary')
    assert len(requests) == 1
    assert all(client.is_closed for client in clients)


@pytest.mark.asyncio
@pytest.mark.parametrize('place_types,observed_count', [(['cafe'], 1), ([], 0)])
async def test_same_day_five_photo_api_and_reported_hashtag_error_complete_over_sdk_wire(
    offline_wire, mocker, place_types, observed_count,
):
    from app.main import app
    from tests.test_behavior_evidence import full_profile, request, sse_events
    from tests.test_behavior_statistics import photo
    from tests.test_taste_summary import draft_for

    requests, contexts = [], []
    mocker.patch.object(settings, 'INTERNAL_API_KEY', 'offline-api-key')
    mocker.patch.object(settings, 'GOOGLE_MAPS_API_KEY', '')
    def respond(http_request):
        requests.append(http_request)
        body = json.loads(http_request.content)
        if len(requests) == 1:
            return completion(full_profile(['warm_region']).model_dump())
        assert len(requests) == 2
        context = body['messages'][-1]['content'].split('\n', 1)[1]
        contexts.append(json.loads(context))
        output = draft_for(context).model_dump()
        output['hashtags'] = ['#미식탐방 shopping', '#쇼핑투어', '#자연풍경']
        return completion(output)
    clients = offline_wire(respond)
    items = [photo(str(index), types=place_types) for index in range(5)]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        response = await client.post('/internal/ai/taste-profile/analysis',
                                     json=request(items).model_dump(mode='json'),
                                     headers={'X-Internal-Api-Key': 'offline-api-key'})
    assert response.status_code == 200
    events = sse_events(response)
    assert [kind for kind, _ in events] == ['progress', 'progress', 'complete']
    summary = events[-1][1]['summary']
    assert len(summary['hashtags']) == len(set(summary['hashtags'])) == 3
    assert set(summary['hashtags']) <= set(taste_profile_chains.SAFE_TRAVEL_HASHTAGS)
    assert len(summary['types']) == 3
    assert sum(item['isObserved'] for item in contexts[0]['types']) == observed_count
    assert all(item['score'] == 50 for item in summary['types'])
    assert all('미확인' not in item['typeName'] for item in summary['types'])
    assert sum(item['typeCode'].startswith('RECORD_') for item in summary['types']) == 3 - observed_count
    assert len(requests) == 2
    assert all(str(item.url) == 'https://gateway.abto.app/v1/chat/completions' for item in requests)
    assert len(clients) == 4 and all(client.is_closed for client in clients)


@pytest.mark.asyncio
async def test_unsupported_city_requests_only_a_replacement_over_sdk_wire(offline_wire):
    from app.services.behavior_service import _summarize_profile
    from tests.test_taste_summary import draft_for, three_interest_context

    _, _, context = three_interest_context()
    requests = []

    def respond(http_request):
        body = json.loads(http_request.content)
        schema = body["response_format"]["json_schema"]["name"]
        requests.append(schema)
        if schema == "TasteSummaryDraft":
            draft = draft_for(json.dumps(context.model_input())).model_dump()
            draft["recommendCity"].update(countryName="중국", cityName="타이베이")
            return completion(draft)
        data = json.loads(body["messages"][-1]["content"])
        assert set(data) == {"recommendationInterests", "retryDestinations"}
        assert {"countryName": "대만", "cityName": "타이베이"} in data["retryDestinations"]
        return completion({"countryName": "대만", "cityName": "타이베이", "reason": "다양한 전시를 즐길 수 있어요."})

    clients = offline_wire(respond)
    summary = await _summarize_profile(context, USER_ID)
    assert requests == ["TasteSummaryDraft", "CityRecommendation"]
    assert summary.recommendCity.countryName == "대만"
    assert summary.recommendCity.cityName == "타이베이"
    assert summary.recommendCity.reason == "다양한 전시를 즐길 수 있어요."
    assert len(clients) == 4 and all(client.is_closed for client in clients)
