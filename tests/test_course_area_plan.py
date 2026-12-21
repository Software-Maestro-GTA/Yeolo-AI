"""Verify the bounded Gemini request for shared city and neighborhood plans."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from app.agent import course_area_plan
from app.agent.course_area_plan import DayAreaPlan, plan_course_areas
from app.agent.course_graph import build_course_graph
from app.agent.tools.verified_maps import (
    Destination,
    InternalPlaceSchema,
    VerifiedPlace,
)
from app.core.config import settings
from app.schemas.course import CourseRequestSchema
from app.services.course_history import CourseHistory, history_key
from tests.test_gemini_parameters import completion
from tests.test_gemini_parameters import offline_wire as _offline_wire

offline_wire = _offline_wire


@pytest.fixture
def planning_request() -> CourseRequestSchema:
    return CourseRequestSchema.model_validate({
        'userId': '550e8400-e29b-41d4-a716-446655440000', 'language': 'ko', 'mbti': 'INTJ',
        'tripCondition': {'destinationCountry': '영국', 'destinationCity': 'York',
                          'startDate': '2026-10-17', 'totalDays': 2, 'budget': 900000},
    })


@pytest.fixture
def destination() -> Destination:
    return Destination('영국', city_name='요크')


@pytest.mark.asyncio
async def test_short_deadline_uses_requested_city_without_opening_sdk(planning_request, destination, mocker, stdout_logs):
    sdk = mocker.patch.object(course_area_plan, 'get_abto')

    result = await plan_course_areas(
        planning_request, destination, recent_areas=[], deadline=asyncio.get_running_loop().time(),
    )

    assert result == (DayAreaPlan(base_city='요크'),) * 2
    sdk.assert_not_called()
    entries = [json.loads(line) for line in stdout_logs.getvalue().splitlines()]
    fallback, = [entry for entry in entries if entry.get("event") == "course_area_fallback"]
    assert fallback["failure_code"] == "insufficient_time"


@pytest.mark.asyncio
@pytest.mark.parametrize(('scope', 'destination', 'reported', 'expected'), [
    (
        'city', Destination('대한민국', city_name='서울'),
        [('서울특별시', ' 서촌 '), ('서울특별시', '북촌')],
        [('서울', '서촌'), ('서울', '북촌')],
    ),
    (
        'region', Destination('미국', city_name='인디애나'),
        [('인디애나폴리스', '매스 애비뉴'), ('라피엣', '다운타운')],
        [('인디애나폴리스', '매스 애비뉴'), ('라피엣', '다운타운')],
    ),
    (
        'city', Destination('영국', city_name='요크'),
        [('요크', '미클게이트')],
        [('요크', ''), ('요크', '')],
    ),
    (
        'city', Destination('영국', city_name='요크'),
        [('요크', '미클게이트'), ('요크', 'https://example.com')],
        [('요크', ''), ('요크', '')],
    ),
    (
        'region', Destination('미국', city_name='인디애나'),
        [('인디애나', '다운타운'), ('라피엣', '다운타운')],
        [('인디애나', ''), ('인디애나', '')],
    ),
])
async def test_every_destination_uses_one_bounded_structured_request_or_falls_back(
    planning_request, offline_wire, scope, destination, reported, expected,
):
    planning_request.tripCondition.destinationCountry = destination.country_name
    planning_request.tripCondition.destinationCity = destination.city_name
    requests = []

    def respond(request):
        requests.append(request)
        return completion({'scope': scope, 'days': [
            {'base_city': city, 'neighborhood': area} for city, area in reported
        ]})

    clients = offline_wire(respond)
    result = await plan_course_areas(planning_request, destination, recent_areas=['요크 / 클리프턴'])

    assert result == tuple(DayAreaPlan(base_city=city, neighborhood=area) for city, area in expected)
    assert len(requests) == 1
    request = requests[0]
    assert request.headers['x-abto-feature-id'] == 'course.candidates.generate'
    assert request.headers['x-abto-device-id'] == str(planning_request.userId)
    assert request.extensions['timeout']['read'] == 10.0
    body = json.loads(request.content)
    assert body['model'] == settings.COURSE_GEMINI_MODEL_NAME
    assert body['max_completion_tokens'] == 800
    assert body['reasoning_effort'] == 'low'
    schema = body['response_format']['json_schema']['schema']
    assert set(schema['properties']) == {'scope', 'days'}
    assert set(schema['$defs']['_AreaDraftDay']['properties']) == {'base_city', 'neighborhood'}
    context = json.loads(body['messages'][-1]['content'])
    assert context['destination'] == destination.city_name
    assert context['country'] == destination.country_name
    assert 'country_code' not in context
    assert context['total_days'] == 2
    assert context['recent_areas'] == ['요크 / 클리프턴']
    assert len(clients) == 2 and all(client.is_closed for client in clients)


@pytest.mark.asyncio
async def test_only_initial_planning_receives_recent_neighborhoods_and_no_request_receives_ids(
    planning_request, destination, offline_wire, mocker, tmp_path,
):
    """Inspect the serialized Gemini requests for a plan, a draft and a dinner repair."""
    planning_request.tripCondition.totalDays = 1
    history = CourseHistory(tmp_path / 'history.sqlite3')
    old = ['요크 / 과거동네2', '요크 / 과거동네4', '요크 / 과거동네5', '요크 / 과거동네6']
    new = ['요크 / 과거동네3', '요크 / 과거동네2', '요크 / 과거동네1']
    for index, areas in enumerate((old, new)):
        ids = {f'historical-place-{index}'}
        await history.record_if_novel(history_key(planning_request), ids, metadata={
            'areas': areas, 'attraction_ids': list(ids),
        })

    visits = [
        {'name': '미술관', 'category': 'CULTURE'}, {'name': '공원', 'category': 'NATURE'},
        {'name': '전망대', 'category': 'SPOT'}, {'name': '점심식당', 'category': 'FOOD', 'meal': 'lunch'},
    ]
    dinner = {'name': '저녁식당', 'category': 'FOOD', 'meal': 'dinner'}
    responses = iter([
        {'scope': 'city', 'days': [{'base_city': '요크', 'neighborhood': '새동네'}]},
        {'title': '요크', 'days': [{'candidates': visits}]},
        {'title': '요크', 'days': [{'candidates': [dinner]}]},
    ])
    bodies = []

    def respond(request):
        bodies.append(json.loads(request.content))
        return completion(next(responses))

    offline_wire(respond)
    provider = mocker.Mock()
    provider.resolve_destination = AsyncMock(return_value=destination)
    names = {item['name']: f'new-{index}' for index, item in enumerate([*visits, dinner])}
    provider.search = AsyncMock(side_effect=lambda candidate, _: VerifiedPlace(InternalPlaceSchema(
        placeId=names[candidate.name], placeName=candidate.name, category=candidate.category,
    )))
    mocker.patch('app.agent.course_nodes.write_place_copy', side_effect=lambda request, course, **kw: course)
    result = await build_course_graph(provider, history).ainvoke({'request': planning_request})

    assert len(result['course'].itinerary.days[0].stops) == 5
    plan, draft, repair = bodies
    assert 'historical-place-' not in json.dumps(bodies)
    assert json.loads(plan['messages'][-1]['content'])['recent_areas'] == [*new, old[1], old[2]]
    for body in (draft, repair):
        payload = json.dumps(body, ensure_ascii=False)
        assert '과거동네' not in payload and '최근 장소 ID' not in payload
        assert '요크 / 새동네' in payload
    assert '저녁 식당 1곳 부족' in repair['messages'][-1]['content']


@pytest.mark.asyncio
async def test_cancellation_propagates_after_closing_sdk_clients(planning_request, destination, offline_wire):
    entered = asyncio.Event()

    async def wait_for_cancellation(request):
        entered.set()
        await asyncio.Event().wait()

    clients = offline_wire(wait_for_cancellation)
    task = asyncio.create_task(plan_course_areas(planning_request, destination, recent_areas=[]))
    await asyncio.wait_for(entered.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(clients) == 2 and all(client.is_closed for client in clients)
