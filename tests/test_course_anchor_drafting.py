"""Verify that date-specific anchors share daily model calls and survive repair."""

from collections import Counter

import pytest
from pydantic import ValidationError

from app.agent.course_area_plan import DayAreaPlan
from app.agent.course_drafting import draft_candidates
from app.agent.course_state import (
    Candidate,
    CourseDraft,
    DayTravelEstimate,
    DraftDay,
    PartialDraftError,
    TransportEstimate,
)
from app.schemas.course import CourseRequestSchema
from app.schemas.course_anchors import (
    AirportCandidate,
    AnchorCandidates,
    NamedLodgingCandidate,
)


@pytest.fixture
def anchor_request():
    return CourseRequestSchema.model_validate({
        'userId': '550e8400-e29b-41d4-a716-446655440000', 'language': 'ko', 'mbti': 'INTJ',
        'tripCondition': {'destinationCountry': '일본', 'destinationCity': '도쿄',
                          'startDate': '2026-10-17', 'totalDays': 3, 'budget': 900000},
    })


def anchors(lodging='검증할 호텔'):
    return AnchorCandidates(
        arrival_airports=[AirportCandidate(name='羽田空港', display_name='하네다 공항', iata_code='HND')],
        departure_airports=[AirportCandidate(name='成田国際空港', display_name='나리타 공항', iata_code='NRT')],
        lodgings=[NamedLodgingCandidate(name=lodging)],
    )


def day_draft(index, proposed=None, costs=None):
    return CourseDraft(
        title='도쿄 여행',
        days=[DraftDay(
            candidates=[Candidate(name=f'{index}-{slot}', category='SPOT') for slot in range(9)],
            anchor_candidates=proposed or AnchorCandidates(),
            travel_estimate=costs or DayTravelEstimate(),
        )],
    )


def assignments(call):
    return (call['generate_arrival_airports'], call['generate_departure_airports'], call['generate_lodgings'])


def test_malformed_optional_anchors_keep_valid_siblings_and_required_visits():
    raw = day_draft(0).model_dump()
    raw['days'][0]['anchor_candidates'] = {
        'arrival_airports': [None, {'name': '공항', 'iata_code': 'invalid'},
                             {'name': ' 하네다 공항 ', 'iata_code': 'HND'},
                             {'name': '중복 공항', 'iata_code': 'HND'},
                             {'name': '나리타 공항', 'iata_code': 'NRT'},
                             {'name': '다른 공항', 'iata_code': 'KIX'}],
        'departure_airports': [{'name': ' 하네다 공항 ', 'iata_code': 'HND'}],
        'lodgings': ['잘못된 항목', {'name': ' '}, {'name': 123},
                     {'name': ' 실제 호텔 ', 'display_name': ' 실제 호텔 본관 '}],
    }
    result = CourseDraft.model_validate(raw).days[0]
    assert len(result.candidates) == 9
    assert [item.iata_code for item in result.anchor_candidates.arrival_airports] == ['HND', 'NRT']
    assert [item.iata_code for item in result.anchor_candidates.departure_airports] == ['HND']
    assert [item.name for item in result.anchor_candidates.lodgings] == ['실제 호텔']
    assert result.anchor_candidates.lodgings[0].display_name == '실제 호텔 본관'
    raw['days'][0]['anchor_candidates'] = 'malformed optional block'
    assert CourseDraft.model_validate(raw).days[0].anchor_candidates == AnchorCandidates()


def test_airport_code_whitespace_and_case_normalize_before_validation_and_deduplication():
    """Harmless model formatting must not drop a real candidate or use both slots."""
    candidate = AirportCandidate(name='하네다 공항', iata_code=' hnd ')
    assert candidate.iata_code == 'HND'
    result = AnchorCandidates.model_validate({'arrival_airports': [
        {'name': '하네다 공항', 'iata_code': ' hnd '},
        {'name': 'Haneda Airport', 'iata_code': 'HND'},
        {'name': '나리타 공항', 'iata_code': 'nrt'},
    ]})
    assert [airport.iata_code for airport in result.arrival_airports] == ['HND', 'NRT']


@pytest.mark.parametrize('invalid_code', [123, 'HND-NRT', '東京'])
def test_airport_code_normalization_does_not_invent_missing_or_invalid_codes(invalid_code):
    """Normalization only fixes case and padding, not invalid airport identifiers."""
    with pytest.raises(ValidationError):
        AirportCandidate(name='검증 전 공항', iata_code=invalid_code)
    result = AnchorCandidates.model_validate({
        'departure_airports': [{'name': '검증 전 공항', 'iata_code': invalid_code}],
    })
    assert result.departure_airports == []


@pytest.mark.asyncio
@pytest.mark.parametrize(('total_days', 'airports_required', 'roles'), [
    (3, True, [(True, False, True), (False, False, True), (False, True, False)]),
    (3, False, [(False, False, True), (False, False, True), (False, False, False)]),
    (1, True, [(True, True, False)]),
    (1, False, [(False, False, False)]),
])
async def test_date_roles_share_existing_calls_and_ignore_inapplicable_proposals(
    mocker, anchor_request, total_days, airports_required, roles,
):
    anchor_request.tripCondition.totalDays = total_days
    calls = {}

    async def generate(request, *, feedback='', day_index, **kwargs):
        assert day_index not in calls
        calls[day_index] = kwargs
        return day_draft(day_index, anchors(lodging=f'호텔 {day_index}'))

    mocker.patch('app.agent.course_drafting._draft_day_candidates', side_effect=generate)
    result = await draft_candidates(anchor_request, airports_required=airports_required)
    assert len(calls) == total_days
    for index, (day, role) in enumerate(zip(result.days, roles, strict=True)):
        assert assignments(calls[index]) == role
        assert calls[index]['area_plan'] == (DayAreaPlan(base_city='도쿄'),) * total_days
        assert len(day.candidates) == 9
        expected = AnchorCandidates(
            arrival_airports=anchors().arrival_airports if role[0] else [],
            departure_airports=anchors().departure_airports if role[1] else [],
            lodgings=anchors(lodging=f'호텔 {index}').lodgings if role[2] else [],
        )
        assert day.anchor_candidates == expected


@pytest.mark.asyncio
async def test_partial_failure_retains_other_dates_and_repairs_only_the_missing_date(mocker, anchor_request):
    calls = Counter()
    passed_plans = []
    plan = tuple(DayAreaPlan(base_city='도쿄', neighborhood=name) for name in ('우에노', '아사쿠사', '긴자'))

    async def generate(request, *, feedback='', day_index, **kwargs):
        calls[day_index] += 1
        passed_plans.append(kwargs['area_plan'])
        if day_index == 1 and calls[day_index] <= 2:
            raise TimeoutError('temporary model timeout')
        return day_draft(day_index, anchors(lodging=f'호텔 {day_index}'))

    mocker.patch('app.agent.course_drafting._draft_day_candidates', side_effect=generate)
    with pytest.raises(PartialDraftError) as raised:
        await draft_candidates(anchor_request, airports_required=True, area_plan=plan)
    partial = raised.value
    assert set(partial.days) == {0, 2}
    assert partial.days[0].anchor_candidates.arrival_airports == anchors().arrival_airports
    assert partial.days[2].anchor_candidates.departure_airports == anchors().departure_airports
    result = await draft_candidates(
        anchor_request, pending_days=[1], existing_days=partial.days,
        airports_required=True, area_plan=plan,
    )
    assert calls == Counter({0: 1, 1: 3, 2: 1})
    assert passed_plans == [plan] * 5
    assert result.days[0] == partial.days[0]
    assert result.days[2] == partial.days[2]
    assert result.days[1].anchor_candidates.lodgings == anchors(lodging='호텔 1').lodgings
    for index, day in enumerate(result.days):
        assert day.candidates == day_draft(index).days[0].candidates


@pytest.mark.asyncio
async def test_invalid_visit_categories_preserve_valid_anchors_and_estimates_for_refill(mocker, anchor_request):
    costs = DayTravelEstimate(
        arrival_transport=TransportEstimate(mode='air', cost_krw=111_000), lodging_cost=80_000,
    )
    raw = day_draft(0, anchors(), costs).model_dump()
    raw['days'][0]['candidates'] = [{'name': '도쿄 국립박물관', 'category': '박물관'}]
    first = CourseDraft.model_validate(raw).days[0]
    assert first.candidates == []
    boundary = mocker.patch('app.agent.course_drafting._draft_day_candidates', return_value=day_draft(0))
    result = await draft_candidates(
        anchor_request, pending_days=[0], existing_days={i: day_draft(i).days[0] for i in (1, 2)},
        existing_anchors={0: first.anchor_candidates}, existing_travel_estimates={0: first.travel_estimate},
    )
    boundary.assert_awaited_once()
    options = boundary.call_args.kwargs
    assert assignments(options) == (False, False, False)
    assert not options['estimate_arrival_transport'] and not options['estimate_lodging']
    assert result.days[0].travel_estimate == costs
    assert result.days[0].anchor_candidates.lodgings == anchors().lodgings
    assert result.days[0].anchor_candidates.arrival_airports == anchors().arrival_airports


@pytest.mark.asyncio
async def test_sightseeing_repair_only_requests_missing_anchor_roles(mocker, anchor_request):
    retained = AnchorCandidates(arrival_airports=anchors().arrival_airports)
    proposed = AnchorCandidates(
        arrival_airports=anchors().departure_airports,
        departure_airports=anchors().departure_airports,
        lodgings=anchors(lodging='새 숙소').lodgings,
    )
    boundary = mocker.patch('app.agent.course_drafting._draft_day_candidates', return_value=day_draft(0, proposed))
    result = await draft_candidates(
        anchor_request, pending_days=[0],
        existing_days={index: day_draft(index).days[0] for index in (1, 2)},
        existing_anchors={0: retained}, airports_required=True,
    )
    boundary.assert_awaited_once()
    assert assignments(boundary.call_args.kwargs) == (False, False, True)
    assert result.days[0].anchor_candidates == AnchorCandidates(
        arrival_airports=retained.arrival_airports, lodgings=proposed.lodgings,
    )


def test_invalid_optional_costs_preserve_valid_estimates_and_visits():
    raw = day_draft(0).model_dump()
    raw['days'][0]['travel_estimate'] = {
        'arrival_transport': {'mode': 'ground', 'cost_krw': '15000'},
        'departure_transport': {'mode': 'submarine', 'cost_krw': 5000},
        'lodging_cost': 83_000,
    }
    day = CourseDraft.model_validate(raw).days[0]
    assert len(day.candidates) == 9
    assert day.travel_estimate == DayTravelEstimate(
        arrival_transport=TransportEstimate(mode='ground'), lodging_cost=83_000,
    )
    raw['days'][0]['travel_estimate'] = {
        'arrival_transport': {'mode': 'air', 'cost_krw': 10**80},
        'departure_transport': {'mode': 'none', 'cost_krw': 10_000},
        'lodging_cost': 10**80,
    }
    assert CourseDraft.model_validate(raw).days[0].travel_estimate == DayTravelEstimate(
        arrival_transport=TransportEstimate(mode='air'), departure_transport=TransportEstimate(mode='none'),
    )
    raw['days'][0]['travel_estimate'] = None
    assert CourseDraft.model_validate(raw).days[0].travel_estimate == DayTravelEstimate()


@pytest.mark.asyncio
async def test_each_date_estimates_only_applicable_costs_and_drops_non_air_anchors(mocker, anchor_request):
    calls = {}

    async def generate(request, *, feedback='', day_index, **kwargs):
        calls[day_index] = kwargs
        return day_draft(day_index, anchors(), DayTravelEstimate(
            arrival_transport=TransportEstimate(mode='ground', cost_krw=42_000),
            departure_transport=TransportEstimate(mode='air', cost_krw=182_000),
            lodging_cost=91_000 + day_index,
        ))

    mocker.patch('app.agent.course_drafting._draft_day_candidates', side_effect=generate)
    days = (await draft_candidates(anchor_request)).days

    assert len(calls) == 3
    assert [
        tuple(calls[index][field] for field in ('estimate_arrival_transport', 'estimate_departure_transport', 'estimate_lodging'))
        for index in range(3)
    ] == [(True, False, True), (False, False, True), (False, True, False)]
    assert days[0].travel_estimate == DayTravelEstimate(
        arrival_transport=TransportEstimate(mode='ground', cost_krw=42_000), lodging_cost=91_000,
    )
    assert not days[0].anchor_candidates.arrival_airports
    assert days[1].travel_estimate == DayTravelEstimate(lodging_cost=91_001)
    assert days[2].travel_estimate == DayTravelEstimate(
        departure_transport=TransportEstimate(mode='air', cost_krw=182_000),
    )
    assert days[2].anchor_candidates.departure_airports == anchors().departure_airports


@pytest.mark.asyncio
async def test_repair_estimates_only_missing_costs_and_keeps_known_costs(mocker, anchor_request):
    anchor_request.tripCondition.totalDays = 1
    retained = DayTravelEstimate(
        arrival_transport=TransportEstimate(mode='air', cost_krw=111_000),
        departure_transport=TransportEstimate(mode='air'),
    )
    updated = DayTravelEstimate(
        arrival_transport=TransportEstimate(mode='ground', cost_krw=2000),
        departure_transport=TransportEstimate(mode='air', cost_krw=112_000),
        lodging_cost=97_000,
    )
    boundary = mocker.patch(
        'app.agent.course_drafting._draft_day_candidates', return_value=day_draft(0, anchors(), updated),
    )

    draft = await draft_candidates(anchor_request, existing_travel_estimates={0: retained})

    assert boundary.call_args.kwargs['retained_estimates'] == retained
    assert boundary.call_args.kwargs['estimate_departure_transport']
    assert not boundary.call_args.kwargs['estimate_arrival_transport']
    assert not boundary.call_args.kwargs['estimate_lodging']
    assert draft.days[0].travel_estimate == DayTravelEstimate(
        arrival_transport=retained.arrival_transport, departure_transport=updated.departure_transport,
    )
