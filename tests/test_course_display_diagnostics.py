"""Exercise the graph's place-copy diagnostics through the real SDK."""

import json

import httpx
import pytest
from langchain_core.callbacks import AsyncCallbackHandler

from app.agent.course_graph import build_course_graph
from app.services.course_place_copy import write_place_copy
from tests.test_course_graph import graph_dependencies as _graph_dependencies
from tests.test_course_graph import request_data as _request_data
from tests.test_course_place_copy import completion, facts, reviewed
from tests.test_course_place_copy import wire as _wire

graph_dependencies = _graph_dependencies
request_data = _request_data
wire = _wire


class ChainNames(AsyncCallbackHandler):
    """Collect local trace names/metadata without sending anything to LangSmith."""

    def __init__(self):
        self.starts = []

    async def on_chain_start(self, serialized, inputs, *, run_id, **kwargs):
        self.starts.append((kwargs.get('name'), kwargs.get('metadata', {})))


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', [
    None, 'writing', 'writing_retry', 'review', 'validation', 'grounding',
])
async def test_writer_keeps_optional_failures_visible_without_changing_public_course_facts(
    request_data, graph_dependencies, wire, mocker, caplog, failure,
):
    provider, history, _, _, _ = graph_dependencies
    mocker.patch('app.agent.course_nodes.write_place_copy', side_effect=write_place_copy)

    writers = 0

    def outage():
        return httpx.Response(503, json={'error': {'message': 'private-provider-key private response', 'type': 'server_error'}})

    def respond(request):
        nonlocal writers
        body = json.loads(request.content)
        schema = body['response_format']['json_schema']['name']
        content = body['messages'][-1]['content']
        assert schema in {'PlaceCopyBatch', 'CopyReview'}
        assert 'Target language: ko' in content
        source = json.loads(content.split('Evidence:\n')[1].split('\nProposed copy:')[0])
        if schema == 'PlaceCopyBatch':
            writers += 1
            if failure == 'writing' or (failure == 'writing_retry' and writers == 1):
                return outage()
        output = {'stops': [{
            'slot': unit['slot'],
            'reason': f'{"가나다라마바사아자차카타파"[index]} 방문 경험을 일정에 더했어요.',
            'memo': f'{"가나다라마바사아자차카타파"[index]} 주제를 골라 현장 안내를 살펴보세요.',
        } for index, unit in enumerate(source)]}
        if schema == 'CopyReview':
            if failure == 'review':
                return outage()
            review = reviewed(output)
            if failure == 'grounding':
                for item in review['stops']:
                    item['reason_supported'] = False
            return completion(review)
        if failure == 'validation':
            for item in output['stops']:
                item['memo'] = '입장료는 1000원이에요.'
        return completion(output)

    _, clients = wire(respond)
    recorder = ChainNames()
    updates = []
    finalized_facts = None
    async for update in build_course_graph(provider, history).astream(
        {'request': request_data, 'attempt': 0}, stream_mode='updates', config={'callbacks': [recorder]},
    ):
        updates.append(update)
        if 'finalize' in update:
            finalized_facts = facts(update['finalize']['course'])
    names = [name for update in updates for name in update]
    assert names[-3:] == ['finalize', 'generate_place_copy', 'finalize_course']
    assert not {'attach_lodging', 'attach_airports', 'translate_display'}.intersection(names)
    generated = next(update['generate_place_copy'] for update in updates if 'generate_place_copy' in update)
    assert set(generated['display_diagnostics']) == {'place_copy'}
    copy = generated['display_diagnostics']['place_copy']
    copy_failed = failure in {'writing', 'review', 'validation', 'grounding'}
    expected_copy = 'partial' if failure in {'validation', 'grounding'} else 'failed' if copy_failed else 'success'
    assert copy['status'] == expected_copy
    assert (copy['total'], copy['completed'], copy['missing']) == (5, 0 if copy_failed else 5, 5 if copy_failed else 0)
    assert copy['retries'] == int(copy_failed or failure == 'writing_retry')
    if failure:
        phase, reason = {
            'writing': ('place_copy_write', 'exception'),
            'writing_retry': ('place_copy_write', 'exception'),
            'review': ('place_copy_review', 'exception'),
            'validation': ('place_copy_validation', 'invalid_text'),
            'grounding': ('place_copy_review', 'unsupported'),
        }[failure]
        errors = [item for item in copy['failures'] if item['phase'] == phase and item['reason'] == reason]
        assert errors
        if reason == 'exception':
            assert errors[0]['status_code'] == 503 and errors[0]['error_type']
        if phase in {'place_copy_write', 'place_copy_review'}:
            assert (errors[0]['day'], errors[0]['batch'], errors[0]['attempt']) == (1, 1, 1)
    chain_names = [name for name, _ in recorder.starts]
    assert 'course_place_copy_write' in chain_names
    if failure != 'writing':
        assert 'course_place_copy_review' in chain_names
    writer_metadata = next(meta for name, meta in recorder.starts if name == 'course_place_copy_write')
    assert {key: writer_metadata[key] for key in ('display_stage', 'day', 'batch', 'attempt')} == {
        'display_stage': 'place_copy', 'day': 1, 'batch': 1, 'attempt': 1,
    }
    final = updates[-1]['finalize_course']['course']
    if failure in {'validation', 'grounding'}:
        retained_field = 'reason' if failure == 'validation' else 'memo'
        rejected_field = 'memo' if failure == 'validation' else 'reason'
        assert all(getattr(stop, retained_field) and not getattr(stop, rejected_field)
                   for day in final.itinerary.days for stop in day.stops)
    assert facts(final) == finalized_facts
    assert 'display_diagnostics' not in final.model_dump(by_alias=True, context={'public_response': True})
    assert all(client.is_closed for client in clients)
    diagnostic_text = json.dumps(generated['display_diagnostics'], ensure_ascii=False)
    assert 'private-provider-key' not in diagnostic_text + caplog.text
    assert 'private response' not in diagnostic_text + caplog.text
    assert str(request_data.userId) not in diagnostic_text
