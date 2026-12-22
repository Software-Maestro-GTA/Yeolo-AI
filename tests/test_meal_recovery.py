"""Exercise the four-day incident with the real graph and offline Places responses."""

import asyncio
import json

import httpx
import pytest

from app.agent.course_area_plan import DayAreaPlan
from app.agent.course_graph import build_course_graph
from app.agent.course_state import (
    Candidate,
    CourseDraft,
    CourseGenerationError,
    DraftDay,
)
from app.agent.tools.verified_maps import VerifiedMapsProvider
from tests.test_course_graph import graph_dependencies as _graph_dependencies
from tests.test_course_graph import request_data as _request_data

graph_dependencies = _graph_dependencies
request_data = _request_data


@pytest.mark.asyncio
async def test_four_day_third_lunch_recovers_on_final_refill(
    request_data, graph_dependencies, mocker, stdout_logs,
):
    """Only day three can expand its failed lunch search. Keep every other slot."""
    _, history, llm, draft, _ = graph_dependencies
    request_data.tripCondition.totalDays = 4
    plan = tuple(DayAreaPlan(base_city='서울', neighborhood=f'동네{i}') for i in range(1, 5))
    mocker.patch('app.agent.course_nodes.plan_course_areas', return_value=plan)
    days = [DraftDay(candidates=[
        c.model_copy(update={'name': f'day{i}-{n}'}) for n, c in enumerate(draft.days[0].candidates)
    ]) for i in range(1, 5)]
    lunch = Candidate(name='Restaurant A', display_name='식당 에이', category='FOOD', meal='lunch')
    days[2].candidates[1] = lunch
    first = lunch.model_copy(update={'name': 'Restaurant B', 'display_name': '식당 비'})
    final = Candidate(name='Cafe C', display_name='카페 씨', category='CAFE', meal='lunch', meal_menu='토마토 파스타')
    repeated = lunch.model_copy(update={'name': '식당에이', 'display_name': 'RestaurantA'})
    llm.side_effect = [
        CourseDraft(title='서울', days=days),
        CourseDraft(title='서울', days=[*days[:2], DraftDay(candidates=[first]), days[3]]),
        CourseDraft(title='서울', days=[*days[:2], DraftDay(candidates=[repeated, first, final]), days[3]]),
    ]
    queries = []

    def respond(outgoing):
        body = json.loads(outgoing.content)
        name, *scope = body['textQuery'].split(', ')
        queries.append((name, scope))
        if name in (lunch.name, lunch.display_name):
            ids = []
        elif name in (first.name, first.display_name):
            ids = ['branch1' if name == first.name else 'branch2']
        elif name in (final.name, final.display_name):
            assert body['includedType'] == 'cafe' and body['strictTypeFiltering']
            ids = ['cafe'] if name == final.name else []
        else:
            ids = [name]
        return httpx.Response(200, json={'places': [{'id': value} for value in ids]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = VerifiedMapsProvider(client=client, api_key='offline')
        state = await build_course_graph(provider, history).ainvoke({'request': request_data})

    assert [call.kwargs['pending_days'] for call in llm.await_args_list] == [[0, 1, 2, 3], [2], [2]]
    assert state['meal_refills'] == {2: 2}
    first_feedback, last_feedback = [call.kwargs['day_feedback'][2] for call in llm.await_args_list[1:]]
    assert '점심 식당 1곳 부족 → 후보 3곳' in first_feedback and '인접 동네' not in first_feedback
    assert '점심 식당 1곳 부족 → 후보 4곳' in last_feedback and '인접 동네' in last_feedback
    assert all(name in last_feedback for name in (lunch.name, lunch.display_name, first.name, first.display_name))
    assert len(queries) == 19 + 6
    for name, scope in queries:
        if name in (final.name, final.display_name):
            assert scope == ['서울', '대한민국']
        elif name in (first.name, first.display_name, lunch.name, lunch.display_name):
            assert scope == ['동네3', '서울', '대한민국']
    assert state['area_plan'] == plan
    for i, day in enumerate(state['course'].itinerary.days, 1):
        assert [stop.place.placeId for stop in day.stops] == [
            'cafe' if i == 3 and n == 1 else f'day{i}-{n}' for n in range(5)
        ]
    logs = [json.loads(line) for line in stdout_logs.getvalue().splitlines()]
    meals = [entry for entry in logs if entry.get('event') == 'meal_verification_summary'
             and entry['day'] == 3 and entry['meal'] == 'lunch']
    assert [entry['next_action'] for entry in meals] == ['refill', 'refill', 'selected']
    assert [entry['rejection_reasons'] for entry in meals] == [
        {'both_names_not_found': 1}, {'place_id_mismatch': 1}, {'repeated_candidate': 2},
    ]
    assert [entry['maps_requests'] for entry in meals] == [2, 2, 2]
    assert meals[-1]['candidate_count'] == 3 and meals[-1]['fallback_count'] == 1
    assert meals[-1]['selected_match'] == 'local_only'
    assert meals[-1]['missing_labels'] == {'display_name_not_found': 1}
    assert all(secret not in stdout_logs.getvalue() for secret in (
        'branch1', 'Restaurant A', '식당 비', '카페 씨', '토마토 파스타',
    ))


@pytest.mark.asyncio
async def test_meal_refill_respects_shared_deadline(request_data, graph_dependencies, stdout_logs):
    provider, history, llm, draft, _ = graph_dependencies
    draft.days[0].candidates = [c for c in draft.days[0].candidates if c.meal != 'dinner']
    with pytest.raises(CourseGenerationError) as failure:
        await build_course_graph(provider, history).ainvoke({
            'request': request_data, 'deadline': asyncio.get_running_loop().time() + 8,
        })
    llm.assert_awaited_once()
    assert failure.value.missing_slots == [{'day': 1, 'dinner': 1}]
    logs = [json.loads(line) for line in stdout_logs.getvalue().splitlines()]
    dinner, = [event for event in logs if event.get('meal') == 'dinner']
    assert dinner['next_action'] == 'stop' and dinner['rejection_reasons'] == {'no_candidate': 1}


@pytest.mark.asyncio
async def test_used_lunch_cannot_reappear_after_search_scope_expands(
    request_data, graph_dependencies, mocker, stdout_logs,
):
    from tests.test_course_contract_v2 import add_second_day

    provider, history, llm, draft, places = graph_dependencies
    add_second_day(request_data, draft, places)
    same_area = DayAreaPlan(base_city='서울', neighborhood='성수동')
    mocker.patch('app.agent.course_nodes.plan_course_areas', return_value=(same_area, same_area))
    used_lunch = draft.days[0].candidates[1]
    raw = draft.model_dump()
    raw['days'][1]['candidates'][1] = {
        'name': '카페', 'category': 'CAFE', 'meal': 'lunch', 'meal_menu': '딸기 케이크',
    }
    refill = CourseDraft(title='서울', days=[draft.days[0], DraftDay(candidates=[used_lunch])])
    llm.side_effect = [CourseDraft.model_validate(raw), refill, refill]
    with pytest.raises(CourseGenerationError) as failure:
        await build_course_graph(provider, history).ainvoke({'request': request_data})
    assert failure.value.code == 'meal_refill_exhausted'
    assert failure.value.missing_slots == [{'day': 2, 'lunch': 1}]
    assert [call.args[0].name for call in provider.search.await_args_list].count(used_lunch.name) == 1
    logs = [json.loads(line) for line in stdout_logs.getvalue().splitlines()]
    meals = [entry for entry in logs if entry.get('day') == 2 and entry.get('meal') == 'lunch']
    assert [entry['rejection_reasons'] for entry in meals] == [
        {'invalid_meal_category': 1}, {'duplicate_place_id': 1}, {'repeated_candidate': 1},
    ]
    assert meals[-1]['next_action'] == 'exhausted'
