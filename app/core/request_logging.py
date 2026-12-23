"""Track HTTP and SSE outcomes until the response has finished sending."""

import asyncio
import json
import logging
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass, field
from http import HTTPStatus
from time import perf_counter
from uuid import uuid4

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)

_OPERATIONS = {
    '/internal/ai/courses': 'course_generation',
    '/internal/ai/taste-profile/analysis': 'taste_analysis',
    '/internal/ai/taste-profile/behavior': 'taste_analysis',
}


@dataclass
class RequestOutcome:
    """Mutable outcome shared with child tasks belonging to one HTTP request."""

    request_id: str
    operation: str | None = None
    stage: str = 'preflight'
    draft_round: int = 0
    total_days: int | None = None
    meal_rejections: dict[tuple[int, str], Counter[str]] = field(default_factory=dict)
    failure_code: str | None = None
    missing_slots: list[dict[str, int]] | None = None
    provider_status: int | None = None
    failure_reason: str | None = None
    error_type: str | None = None
    error_status: int = 500
    exception: Exception | None = None
    stream_complete: bool = False

    def missing_meal_reasons(self) -> dict[str, int] | None:
        """Aggregate only the still-missing slots across all verification rounds."""
        counts = Counter()
        for slot in self.missing_slots or ():
            for meal in ("lunch", "dinner"):
                if slot.get(meal):
                    counts.update(self.meal_rejections.get((slot["day"], meal), {}))
        return dict(counts) or None


request_outcome: ContextVar[RequestOutcome | None] = ContextVar('request_outcome', default=None)


def mark_stage(stage: str, *, draft_round: int | None = None) -> None:
    """Share the current sequential processing stage across SSE and graph tasks."""
    outcome = request_outcome.get()
    if outcome is not None:
        outcome.stage = stage
        if draft_round is not None:
            outcome.draft_round = draft_round


def record_request_failure(
    error: Exception | None = None, *, reason: str | None = None,
    error_type: str | None = None, status_code: int = 500,
    failure_code: str | None = None, missing_slots: list[dict[str, int]] | None = None,
    provider_status: int | None = None,
) -> None:
    """Attach an internal failure to the current request without changing its response.

    Args:
        error: Original exception, retained for server-side traceback logging.
        failure_code: Stable category for monitoring across individual failures.
        missing_slots: Counts of unfilled visits per trip day, without place names.
        provider_status: Upstream HTTP status, distinct from the SSE response.
        reason: Diagnostic message; request bodies and credentials must be omitted.
        error_type: Failure category when no exception is available.
        status_code: Logical failure status, including failures after HTTP 200.
    """
    outcome = request_outcome.get()
    if outcome is not None:
        outcome.error_type = error_type or (type(error).__name__ if error else 'RequestError')
        outcome.failure_code = failure_code or outcome.error_type
        outcome.missing_slots = missing_slots
        outcome.provider_status = provider_status
        # SDK exception messages can include entire responses or credentials.
        if outcome.operation and error is not None and not reason:
            reason = outcome.error_type
        outcome.failure_reason = reason or (str(error) if error else '') or 'Request failed'
        outcome.error_status = status_code
        outcome.exception = error


def record_stream_complete() -> None:
    """Mark the terminal business event; transport completion is checked separately."""
    outcome = request_outcome.get()
    if outcome is not None:
        outcome.stream_complete = True


class RequestLoggingMiddleware:
    """Emit one final outcome per request without buffering successful/SSE bodies.

    Args:
        app: Downstream ASGI application.

    Exceptions before response headers become a sanitized 500. Exceptions after
    headers and cancellation propagate after logging the failed request.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return

        path = scope['path'].removeprefix(scope.get('root_path', ''))
        outcome = RequestOutcome(request_id=uuid4().hex, operation=_OPERATIONS.get(path))
        token = request_outcome.set(outcome)
        started = perf_counter()
        status_code = 500
        response_started = False
        response_complete = False
        streaming = False
        error_body = bytearray()

        async def send_logged(message: Message) -> None:
            nonlocal status_code, response_started, response_complete, streaming
            if message['type'] == 'http.response.start':
                status_code = message['status']
                headers = list(message.get('headers', []))
                streaming = any(
                    key.lower() == b'content-type' and value.startswith(b'text/event-stream')
                    for key, value in headers
                )
                headers = [(key, value) for key, value in headers if key.lower() != b'x-request-id']
                headers.append((b'x-request-id', outcome.request_id.encode('ascii')))
                message = {**message, 'headers': headers}
                response_started = True
            elif message['type'] == 'http.response.body' and status_code >= 400:
                # Only inspect small error responses, never generated courses or metadata.
                error_body.extend(message.get('body', b'')[:max(0, 16384 - len(error_body))])
            await send(message)
            if message['type'] == 'http.response.body' and not message.get('more_body', False):
                response_complete = True

        try:
            await self.app(scope, receive, send_logged)
        except asyncio.CancelledError:
            if outcome.failure_reason is None:
                record_request_failure(reason='Request cancelled or client disconnected', error_type='CancelledError')
            raise
        except Exception as error:
            if outcome.failure_reason is None:
                record_request_failure(error)
            if response_started:
                raise
            response = JSONResponse(status_code=500, content={
                'status': 500, 'message': '서버 내부 오류가 발생했습니다.',
            })
            await response(scope, receive, send_logged)
        finally:
            try:
                if status_code >= 400 and outcome.failure_reason is None:
                    reason = HTTPStatus(status_code).phrase if status_code in HTTPStatus._value2member_map_ else 'HTTP error'
                    try:
                        payload = json.loads(error_body)
                        if isinstance(payload, dict):
                            reason = payload.get('message') or payload.get('detail') or reason
                    except (ValueError, UnicodeDecodeError):
                        pass
                    record_request_failure(reason=str(reason), error_type='HTTPError', status_code=status_code)
                if outcome.failure_reason is None and not response_complete:
                    record_request_failure(reason='Response did not finish sending', error_type='IncompleteResponse')
                if outcome.failure_reason is None and streaming and not outcome.stream_complete:
                    record_request_failure(reason='SSE stream ended without complete event', error_type='IncompleteStream')

                failed = outcome.failure_reason is not None
                if failed or scope['path'] not in ('/health', '/healthz', '/'):
                    level = logging.ERROR if failed and outcome.error_status >= 500 else logging.WARNING if failed else logging.INFO
                    error = outcome.exception
                    logger.log(
                        level, 'Request %s', 'failed' if failed else 'succeeded',
                        extra={'event': 'request_completed', 'request_id': outcome.request_id,
                               'method': scope['method'], 'path': scope['path'],
                               'status_code': status_code, 'duration_ms': round((perf_counter() - started) * 1000, 2),
                               'outcome': 'failure' if failed else 'success',
                               'failure_reason': outcome.failure_reason, 'error_type': outcome.error_type,
                               'failure_code': outcome.failure_code, 'error_status': outcome.error_status if failed else None,
                               'operation': outcome.operation, 'stage': outcome.stage if outcome.operation else None,
                               'draft_round': outcome.draft_round or None, 'missing_slots': outcome.missing_slots,
                               'total_days': outcome.total_days, 'meal_rejections': outcome.missing_meal_reasons(),
                               'provider_status': outcome.provider_status},
                        exc_info=(type(error), error, error.__traceback__) if error else None,
                    )
            finally:
                request_outcome.reset(token)
