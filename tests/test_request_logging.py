"""Verify final request outcomes, JSON stdout and streaming transport failures."""

import asyncio
import io
import json
import logging

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from httpx import ASGITransport, AsyncClient

from app.core.logger import JsonLogFormatter
from app.core.request_logging import (
    RequestLoggingMiddleware,
    record_stream_complete,
    request_outcome,
)
from app.main import http_exception_handler, validation_exception_handler


@pytest.fixture
def logged_app():
    application = FastAPI()
    application.add_middleware(RequestLoggingMiddleware)
    application.add_exception_handler(HTTPException, http_exception_handler)
    application.add_exception_handler(RequestValidationError, validation_exception_handler)
    return application


@pytest.fixture
def stdout_logs(monkeypatch):
    """Capture actual single-line output, including correlation in child tasks."""
    buffer = io.StringIO()
    handler = logging.StreamHandler(buffer)
    handler.setFormatter(JsonLogFormatter())
    root = logging.getLogger()
    monkeypatch.setattr(root, 'handlers', [*root.handlers, handler])
    monkeypatch.setattr(root, 'level', logging.INFO)
    return buffer


def summaries(buffer):
    return [item for line in buffer.getvalue().splitlines()
            if (item := json.loads(line)).get('event') == 'request_completed']


@pytest.mark.asyncio
async def test_success_and_parallel_request_correlation(logged_app, stdout_logs):
    @logged_app.get('/ok')
    async def success():
        async def child():
            await asyncio.sleep(0)
            logging.getLogger(__name__).info('child work')
        await asyncio.create_task(child())
        return {'ok': True}

    async with AsyncClient(transport=ASGITransport(app=logged_app), base_url='http://test') as client:
        responses = await asyncio.gather(client.get('/ok'), client.get('/ok'))
    entries = summaries(stdout_logs)
    ids = {response.headers['x-request-id'] for response in responses}
    assert len(ids) == len(entries) == 2
    assert {entry['request_id'] for entry in entries} == ids
    assert all(entry['outcome'] == 'success' and entry['level'] == 'INFO' for entry in entries)
    assert all(entry['duration_ms'] >= 0 and entry['failure_reason'] is None for entry in entries)
    children = [json.loads(line) for line in stdout_logs.getvalue().splitlines()
                if json.loads(line)['message'] == 'child work']
    assert {entry['request_id'] for entry in children} == ids
    assert request_outcome.get() is None


@pytest.mark.asyncio
@pytest.mark.parametrize('kind,status,reason', [
    ('manual', 401, '내부 인증 실패'),
    ('exception', 502, 'upstream service unavailable'),
    ('validation', 400, 'int_parsing'),
])
async def test_failure_reasons_and_log_levels(logged_app, stdout_logs, kind, status, reason):
    @logged_app.get('/failure')
    async def failure():
        if kind == 'exception':
            raise HTTPException(status_code=502, detail='upstream service unavailable')
        return JSONResponse(status_code=401, content={'message': '내부 인증 실패'})

    @logged_app.get('/validate')
    async def validate(count: int):
        return {'count': count}

    async with AsyncClient(transport=ASGITransport(app=logged_app), base_url='http://test') as client:
        response = await client.get('/validate?count=private-input' if kind == 'validation' else '/failure',
                                    headers={'X-Internal-Api-Key': 'secret-header'})
    entry, = summaries(stdout_logs)
    assert response.status_code == entry['status_code'] == status
    assert entry['outcome'] == 'failure' and reason in entry['failure_reason']
    assert entry['level'] == ('ERROR' if status >= 500 else 'WARNING')
    application_logs = [json.loads(line) for line in stdout_logs.getvalue().splitlines()
                        if json.loads(line)['logger'].startswith('app.')]
    assert 'private-input' not in json.dumps(application_logs)
    assert 'secret-header' not in json.dumps(application_logs)
    if status >= 500:
        assert reason not in response.text


@pytest.mark.asyncio
async def test_sse_logs_only_after_terminal_event_is_sent(logged_app, stdout_logs):
    @logged_app.get('/stream')
    async def stream():
        async def events():
            assert not summaries(stdout_logs)
            yield 'event: progress\ndata: {}\n\n'
            assert not summaries(stdout_logs)
            record_stream_complete()
            yield 'event: complete\ndata: {}\n\n'
        return StreamingResponse(events(), media_type='text/event-stream')

    async with AsyncClient(transport=ASGITransport(app=logged_app), base_url='http://test') as client:
        response = await client.get('/stream')
    entry, = summaries(stdout_logs)
    assert entry['outcome'] == 'success' and entry['status_code'] == 200
    assert 'event: complete' in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', ['missing_complete', 'exception'])
async def test_stream_failures_are_not_reported_as_http_200_success(logged_app, stdout_logs, failure):
    @logged_app.get('/stream')
    async def stream():
        async def events():
            yield 'event: progress\ndata: {}\n\n'
            if failure == 'exception':
                raise RuntimeError('provider failed\nsecond line')
        return StreamingResponse(events(), media_type='text/event-stream')

    async with AsyncClient(transport=ASGITransport(app=logged_app, raise_app_exceptions=False), base_url='http://test') as client:
        response = await client.get('/stream')
        assert response.status_code == 200
    entry, = summaries(stdout_logs)
    assert entry['outcome'] == 'failure' and entry['status_code'] == 200
    assert entry['level'] == 'ERROR' and entry['failure_reason']
    if failure == 'exception':
        assert entry['error_type'] == 'RuntimeError'
        assert 'provider failed\nsecond line' == entry['failure_reason']
        assert 'Traceback' in entry['exception']
    assert request_outcome.get() is None


@pytest.mark.asyncio
async def test_request_cancellation_propagates_and_logs_failure(stdout_logs):
    async def application(scope, receive, send):
        await send({'type': 'http.response.start', 'status': 200, 'headers': []})
        raise asyncio.CancelledError()

    async def send(message):
        pass

    async def receive():
        return {'type': 'http.disconnect'}

    with pytest.raises(asyncio.CancelledError):
        await RequestLoggingMiddleware(application)(
            {'type': 'http', 'method': 'GET', 'path': '/stream'}, receive, send,
        )
    entry, = summaries(stdout_logs)
    assert entry['outcome'] == 'failure' and entry['error_type'] == 'CancelledError'
    assert entry['failure_reason'] == 'Request cancelled or client disconnected'
    assert request_outcome.get() is None


@pytest.mark.asyncio
async def test_failed_delivery_of_complete_event_is_failure(stdout_logs):
    async def application(scope, receive, send):
        await send({'type': 'http.response.start', 'status': 200,
                    'headers': [(b'content-type', b'text/event-stream')]})
        record_stream_complete()
        await send({'type': 'http.response.body', 'body': b'event: complete\n\n'})

    async def send(message):
        if message['type'] == 'http.response.body':
            raise OSError('client connection lost')

    async def receive():
        return {'type': 'http.request', 'body': b''}

    with pytest.raises(OSError):
        await RequestLoggingMiddleware(application)(
            {'type': 'http', 'method': 'GET', 'path': '/stream'}, receive, send,
        )
    entry, = summaries(stdout_logs)
    assert entry['outcome'] == 'failure'
    assert entry['failure_reason'] == 'client connection lost'
