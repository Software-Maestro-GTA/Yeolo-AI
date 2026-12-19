"""Verify the bounded Gemini request for shared city and neighborhood plans."""

import asyncio
import json

import pytest

from app.agent import course_area_plan
from app.agent.course_area_plan import DayAreaPlan, plan_course_areas
from app.agent.tools.verified_maps import Destination
from app.core.config import settings
from app.schemas.course import CourseRequestSchema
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
async def test_short_deadline_uses_requested_city_without_opening_sdk(planning_request, destination, mocker):
    sdk = mocker.patch.object(course_area_plan, 'get_abto')

    result = await plan_course_areas(
        planning_request, destination, recent_areas=[], deadline=asyncio.get_running_loop().time(),
    )

    assert result == (DayAreaPlan(base_city='요크'),) * 2
    sdk.assert_not_called()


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
