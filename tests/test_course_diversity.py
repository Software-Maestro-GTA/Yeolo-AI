"""Verify repeat diversity with real selection, history and graph; paid APIs stay offline."""

import asyncio
import json
import sqlite3
import time
from itertools import combinations
from unittest.mock import AsyncMock

import pytest

from app.agent.course_area_plan import DayAreaPlan
from app.agent.tools.verified_maps import InternalPlaceSchema as PlaceSchema
from app.schemas.course import CourseRequestSchema


def profile(ids, attractions=None, areas=()):
    """Build internal history from IDs and model planned text, never provider content."""
    return {'place_ids': list(ids), 'attraction_ids': list(attractions or ()), 'areas': list(areas)}


@pytest.mark.parametrize(('current', 'attractions', 'recent', 'expected'), [
    ({'a', 'b', 'c', 'd'}, {'a', 'b'}, [profile({'a', 'b', 'c', 'd'}, {'a', 'b'})], (1, 1)),
    ({'a', 'b', 'c', 'x'}, {'a', 'b'}, [profile({'a', 'b', 'c', 'd'}, {'a', 'b'})], (.75, 1)),
    ({'a', 'b', 'x', 'y'}, {'a', 'b'}, [profile({'a', 'b', 'c', 'd'}, {'a', 'b'})], (.5, 1)),
    ({'w', 'x', 'c', 'd'}, {'w', 'x'}, [profile({'a', 'b', 'c', 'd'}, {'a', 'b'})], (.5, 0)),
    ({'a', 'b'}, {'a'}, [profile({'a', 'b', 'c', 'd'}, {'a', 'z'})], (1, 1)),
    ({'a', 'b', 'c', 'd'}, {'a', 'b'}, [profile({'a', 'x', 'y', 'z'}), profile({'b', 'w', 'v', 'u'})], (.25, 0)),
    (set(), set(), [profile(set()), {'place_ids': ['old']}], (0, 0)),
])
def test_overlap_detects_restaurant_only_swaps_and_uses_max_individual_history(current, attractions, recent, expected):
    from app.services.course_diversity import overlap_scores

    result = overlap_scores(current, attractions, recent)
    assert (result['place_overlap'], result['attraction_overlap']) == expected


def test_selection_uses_city_and_neighborhood_from_plan_and_skips_city_only_fallback():
    from app.agent.course_state import Candidate
    from app.agent.tools.verified_maps import VerifiedPlace
    from app.services.course_planning import _selection_metadata

    plan = (
        DayAreaPlan(base_city='Osaka', neighborhood='Central'),
        DayAreaPlan(base_city='Ｔｏｋｙｏ', neighborhood='Central'),
        DayAreaPlan(base_city='Kyoto'),
    )
    selected = [
        [(
            Candidate(name=name, category='SPOT'),
            VerifiedPlace(PlaceSchema(placeId=name, placeName=name, category='SPOT')),
        )]
        for name in ('spot-1', 'spot-2', 'spot-3')
    ]
    assert _selection_metadata(selected, plan) == {
        'attraction_ids': ['spot-1', 'spot-2', 'spot-3'],
        'areas': ['tokyo / central', 'osaka / central'],
    }


@pytest.mark.asyncio
async def test_history_reads_legacy_database_and_new_metadata_without_map_content(tmp_path):
    from app.services.course_history import CourseHistory

    path = tmp_path / 'history.sqlite3'
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE courses (user_key TEXT NOT NULL, signature TEXT NOT NULL, ids TEXT NOT NULL, created REAL NOT NULL, PRIMARY KEY(user_key, signature))')
        db.execute('INSERT INTO courses VALUES (?, ?, ?, ?)', ('user', 'legacy', '["old"]', time.time()))
    history = CourseHistory(path)
    legacy = (await history.recent_profiles('user'))[0]
    assert set(legacy['place_ids']) == {'old'}
    assert not legacy.get('attraction_ids')
    metadata = {'attraction_ids': ['new'], 'areas': ['  Ｓｅｏｕｌ   Forest '], 'experiences': ['nature'], 'address': 'MUST NOT PERSIST', 'latitude': 37.55}
    assert await history.record_if_novel('user', {'new', 'lunch'}, metadata=metadata, max_overlap=.4)
    entries = await CourseHistory(path).recent_profiles('user')
    entry = next(item for item in entries if 'new' in item['place_ids'])
    assert set(entry['attraction_ids']) == {'new'}
    assert entry['areas'] == ['seoul forest']
    assert 'experiences' not in entry
    with sqlite3.connect(path) as db:
        dump = '\n'.join(db.iterdump())
    assert 'MUST NOT PERSIST' not in dump and 'latitude' not in dump and 'experiences' not in dump
    assert await history.recent('user') == [set(item['place_ids']) for item in entries]


@pytest.mark.asyncio
async def test_history_partial_claim_is_atomic_and_old_exact_api_still_works(tmp_path):
    from app.services.course_history import CourseHistory

    history = CourseHistory(tmp_path / 'history.sqlite3')
    claims = await asyncio.gather(*[
        history.record_if_novel('same', {'a', 'b', f'meal-{i}'}, metadata={'attraction_ids': ['a', 'b'], 'areas': ['central']}, max_overlap=.4)
        for i in range(4)
    ])
    assert sum(claims) == 1
    assert len(await history.recent_profiles('same')) == 1
    assert await history.record_if_novel('legacy', {'one', 'two'})
    assert not await history.record_if_novel('legacy', {'two', 'one'})


@pytest.mark.asyncio
async def test_history_ttl_and_per_user_pruning_remove_metadata_together(tmp_path, mocker):
    from app.services.course_history import CourseHistory

    clock = mocker.patch('app.services.course_history.time.time', return_value=1000.)
    history = CourseHistory(tmp_path / 'history.sqlite3', ttl_seconds=10, max_entries=2)
    for number in range(3):
        clock.return_value = 1000. + number
        assert await history.record_if_novel('user', {f'id-{number}'}, metadata={'attraction_ids': [f'id-{number}'], 'areas': [f'area-{number}']})
    entries = await history.recent_profiles('user')
    assert {item['areas'][0] for item in entries} == {'area-1', 'area-2'}
    with sqlite3.connect(history.path) as db:
        assert 'area-0' not in '\n'.join(db.iterdump())
    clock.return_value = 1020.
    assert await history.recent_profiles('user') == []
    with sqlite3.connect(history.path) as db:
        assert not any(f'area-{number}' in '\n'.join(db.iterdump()) for number in range(3))


@pytest.fixture
def diversity_dependencies(tmp_path, mocker):
    from app.agent.course_state import Candidate, CourseDraft, DraftDay
    from app.agent.tools.verified_maps import Destination, VerifiedPlace
    from app.services.course_history import CourseHistory

    request = CourseRequestSchema.model_validate({'userId': '550e8400-e29b-41d4-a716-446655440000', 'language': 'ko', 'mbti': 'INTJ', 'tripCondition': {'destinationCountry': '대한민국', 'destinationCity': '서울특별시', 'startDate': '2026-10-05', 'totalDays': 1, 'budget': 900000}})
    places = {}

    def make_draft(area):
        index = {'광화문 북촌': 0, '성수 서울숲': 1, '마포 망원': 2}[area]
        candidates = []
        for number, (role, category) in enumerate([('none', 'CULTURE'), ('lunch', 'FOOD'), ('none', 'NATURE'), ('dinner', 'FOOD'), ('none', 'ACTIVITY')]):
            name = f'{area}-{number}'
            candidate = Candidate(name=name, meal=role, stay_minutes=45, category=category)
            candidates.append(candidate)
            places[name] = VerifiedPlace(PlaceSchema(placeId=f'places/area-{index}-{number}', placeName=name, category=category))
        return CourseDraft(title=f'계획 {area}', days=[DraftDay(candidates=candidates)])

    drafts = {area: make_draft(area) for area in ('광화문 북촌', '성수 서울숲', '마포 망원')}
    provider = mocker.Mock()
    provider.resolve_destination = AsyncMock(return_value=Destination(country_name='대한민국'))
    provider.search = AsyncMock(side_effect=lambda candidate, destination: places[candidate.name])

    llm = mocker.patch('app.agent.course_nodes.draft_candidates', new_callable=AsyncMock)
    planner = mocker.patch('app.agent.course_nodes.plan_course_areas', return_value=(DayAreaPlan(base_city='서울특별시'),))
    mocker.patch('app.agent.course_nodes.write_place_copy', side_effect=lambda request, course, **kwargs: course)
    history = CourseHistory(tmp_path / 'actual-history.sqlite3')
    return request, provider, history, llm, drafts, places, planner


def course_attractions(course):
    return {stop.place.placeId for day in course.itinerary.days for stop in day.stops if stop.place.category not in {'FOOD', 'CAFE', 'NIGHTLIFE'}}


@pytest.mark.asyncio
async def test_completed_courses_inform_only_the_next_area_plan(diversity_dependencies):
    """The planner receives recent neighborhoods while daily proposals use this trip."""
    from app.agent.course_graph import build_course_graph
    from app.services.course_history import history_key

    request, provider, history, llm, drafts, places, planner = diversity_dependencies
    areas = list(drafts)
    planner.side_effect = [(DayAreaPlan(base_city='서울특별시', neighborhood=area),) for area in areas]
    llm.side_effect = list(drafts.values())
    courses = [
        (await build_course_graph(provider, history).ainvoke({'request': request}))['course']
        for _ in areas
    ]
    assert llm.await_count == len(areas)
    for course, area in zip(courses, areas):
        assert all(area in stop.place.placeName for stop in course.itinerary.days[0].stops)
    for left, right in combinations(courses, 2):
        assert course_attractions(left).isdisjoint(course_attractions(right))
    entries = await history.recent_profiles(history_key(request))
    assert {area for entry in entries for area in entry['areas']} == {f'서울특별시 / {area}' for area in areas}
    assert planner.await_args_list[1].kwargs['recent_areas'] == [f'서울특별시 / {areas[0]}']
    assert planner.await_args_list[2].kwargs['recent_areas'] == [
        f'서울특별시 / {areas[1]}', f'서울특별시 / {areas[0]}',
    ]
    for call, area in zip(llm.await_args_list, areas, strict=True):
        assert call.kwargs['area_plan'][0].neighborhood == area
        assert all(previous not in call.kwargs['feedback'] for previous in areas)
    assert all(call.args[0].name in places for call in provider.search.await_args_list)
    assert not any(key in json.dumps(course.model_dump()) for course in courses for key in ('planned_area', 'experiences', 'place_overlap'))


@pytest.mark.asyncio
async def test_repeated_complete_course_succeeds_without_novelty_redraft(diversity_dependencies):
    from app.agent.course_graph import build_course_graph
    from app.services.course_history import history_key

    request, provider, history, llm, drafts, places, _ = diversity_dependencies
    draft = drafts['광화문 북촌']
    ids = {places[candidate.name].place.placeId for candidate in draft.days[0].candidates}
    assert await history.record_if_novel(history_key(request), ids)
    llm.return_value = draft
    course = (await build_course_graph(provider, history).ainvoke({'request': request}))['course']
    assert {stop.place.placeId for stop in course.itinerary.days[0].stops} == ids
    llm.assert_awaited_once()


@pytest.mark.asyncio
async def test_verified_alternate_neighborhood_in_same_pool_needs_no_extra_llm(diversity_dependencies):
    from app.agent.course_graph import build_course_graph
    from app.agent.course_state import CourseDraft, DraftDay
    from app.services.course_history import history_key

    request, provider, history, llm, drafts, places, _ = diversity_dependencies
    central = drafts['광화문 북촌'].days[0].candidates
    alternate = drafts['성수 서울숲'].days[0].candidates
    ids = {places[candidate.name].place.placeId for candidate in central}
    attractions = {places[candidate.name].place.placeId for candidate in central if candidate.meal == 'none'}
    await history.record_if_novel(history_key(request), ids, metadata={'attraction_ids': list(attractions), 'areas': ['광화문 북촌']})
    llm.return_value = CourseDraft(title='취향과 동선을 유지한 새 권역', reason='대안', days=[DraftDay(candidates=[*central, *alternate])])
    course = (await build_course_graph(provider, history).ainvoke({'request': request, 'attempt': 0}))['course']
    assert all('성수 서울숲' in stop.place.placeName for stop in course.itinerary.days[0].stops)
    assert course_attractions(course).isdisjoint(attractions)
    llm.assert_awaited_once()
    assert provider.search.await_count == 10
    assert len({call.args[0].name for call in provider.search.await_args_list}) == 10


@pytest.mark.asyncio
async def test_first_request_no_history_keeps_existing_calls_and_stream_contract(diversity_dependencies, mocker):
    from app.agent.course_graph import stream_course_generation

    request, provider, history, llm, drafts, _, _ = diversity_dependencies
    llm.return_value = drafts['광화문 북촌']
    provider.__aenter__ = AsyncMock(return_value=provider)
    provider.__aexit__ = AsyncMock(return_value=False)
    mocker.patch('app.agent.course_graph.VerifiedMapsProvider', return_value=provider)
    mocker.patch('app.agent.course_graph.CourseHistory', return_value=history)
    events = [event async for event in stream_course_generation(request)]
    assert events[-1][0] == 'complete' and sum(event == 'complete' for event, _ in events) == 1
    assert all(set(data) == {'step', 'message'} and data['step'] == 'GENERATING_ROUTE' for event, data in events if event == 'progress')
    assert set(events[-1][1]) == {'course'}
    assert events[-1][1]['course']['destinationCity'] == '서울특별시'
    assert provider.search.await_count == 5
    llm.assert_awaited_once()


@pytest.mark.asyncio
async def test_history_core_attractions_exclude_optional_visits(diversity_dependencies):
    """Optional stops cannot dilute the remembered sightseeing core."""
    from uuid import UUID

    from app.agent.course_graph import build_course_graph
    from app.agent.course_state import Candidate
    from app.agent.tools.verified_maps import VerifiedPlace
    from app.services.course_diversity import overlap_scores
    from app.services.course_history import history_key

    request, provider, history, llm, drafts, places, _ = diversity_dependencies
    base = drafts['광화문 북촌']
    core = {places[candidate.name].place.placeId for candidate in base.days[0].candidates if candidate.meal == 'none'}
    for index, category in enumerate(('CAFE', 'FOOD', 'NIGHTLIFE')):
        request.userId = UUID(int=index + 1)
        extra = Candidate(name=f'추가 후보-{category}', category=category, stay_minutes=30)
        places[extra.name] = VerifiedPlace(PlaceSchema(placeId=f'places/extra-{category}', placeName=extra.name, category=category))
        draft = base.model_copy(deep=True)
        draft.days[0].candidates.append(extra)
        llm.return_value = draft
        course = (await build_course_graph(provider, history).ainvoke({'request': request, 'attempt': 0}))['course']
        assert f'places/extra-{category}' in {stop.place.placeId for stop in course.itinerary.days[0].stops}
        remembered = (await history.recent_profiles(history_key(request)))[0]
        assert set(remembered['attraction_ids']) == core
        assert remembered['areas'] == []
        # A completely different food list leaves the same core experience.
        scores = overlap_scores(core | {'new-food-a', 'new-food-b'}, core, [remembered])
        assert scores['place_overlap'] == .6 and scores['attraction_overlap'] == 1.


def test_pool_ranking_prefers_all_novelty_targets_over_zero_core_overlap_alone():
    """Compare novelty across attraction and place overlap."""
    from app.agent.course_state import Candidate
    from app.agent.tools.verified_maps import VerifiedPlace
    from app.services.course_diversity import overlap_scores
    from app.services.course_planning import _diversity_rank

    old_ids = {'shared-core', 'old-core-2', 'old-core-3', 'old-lunch', 'old-dinner'}
    old_core = {'shared-core', 'old-core-2', 'old-core-3'}
    recent = [profile(old_ids, old_core, ['이전 계획 권역'])]
    pool = {}
    for identifier, meal in [
        ('new-core-a', 'none'), ('old-lunch', 'lunch'), ('new-core-b', 'none'), ('old-dinner', 'dinner'),
        ('shared-core', 'none'), ('new-lunch', 'lunch'), ('new-dinner', 'dinner'),
    ]:
        category = 'CULTURE' if meal == 'none' else 'FOOD'
        candidate = Candidate(name=identifier, meal=meal, category=category, stay_minutes=45)
        venue = VerifiedPlace(PlaceSchema(placeId=identifier, placeName=identifier, category=category))
        pool[identifier] = (candidate, venue)
    lower_core_only = [pool[key] for key in ('new-core-a', 'old-lunch', 'new-core-b', 'old-dinner')]
    all_targets = [pool[key] for key in ('new-core-a', 'new-lunch', 'shared-core', 'new-core-b', 'new-dinner')]

    def scores(path):
        return overlap_scores({venue.place.placeId for _, venue in path}, {venue.place.placeId for candidate, venue in path if candidate.meal == 'none'}, recent)

    assert scores(lower_core_only) == {'place_overlap': .5, 'attraction_overlap': 0.}
    assert scores(all_targets) == {'place_overlap': .2, 'attraction_overlap': 1 / 3}
    assert _diversity_rank(all_targets, recent) < _diversity_rank(lower_core_only, recent)
