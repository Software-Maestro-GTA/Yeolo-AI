"""Deliver live graph progress through the existing SSE event contract."""

import asyncio
import json
import logging
import sqlite3
from collections.abc import AsyncGenerator
from contextlib import aclosing, suppress
from datetime import date, timedelta

from fastapi import HTTPException
from openai import APIStatusError

from app.agent.course_graph import stream_course_generation
from app.agent.course_state import CourseGenerationError
from app.agent.tools.verified_maps import MapsProviderError
from app.core.config import settings
from app.core.request_logging import (
    mark_stage,
    record_request_failure,
    record_stream_complete,
)
from app.schemas.course import CourseRequestSchema
from app.services.course_history import CourseHistory
from app.services.course_localization import progress_message

logger = logging.getLogger(__name__)


async def generate_course_service(request: CourseRequestSchema) -> AsyncGenerator[str]:
    """Validate before headers and return a stream of real generation progress.

    Args:
        request: Existing course generation request.
    Returns:
        SSE iterator using only progress/complete and the existing payload fields.
    Raises:
        HTTPException: Invalid input or missing provider configuration before
            response headers are sent. Unavailable history permits generation.

    Once streaming starts, failures emit progress and close without complete.
    Cancellation closes the graph and its outstanding external operations.
    """
    deadline = asyncio.get_running_loop().time() + settings.COURSE_TIMEOUT_SECONDS
    try:
        start = date.fromisoformat(request.tripCondition.startDate)
        start + timedelta(days=request.tripCondition.totalDays - 1)
    except (ValueError, OverflowError):
        raise HTTPException(status_code=400, detail='코스 생성 조건이 올바르지 않습니다.') from None
    if not request.tripCondition.destinationCity.strip() or not request.tripCondition.destinationCountry.strip():
        raise HTTPException(status_code=400, detail='코스 생성 조건이 올바르지 않습니다.')
    if not settings.GEMINI_API_KEY.strip() or not settings.ABTO_CALLING_KEY.strip() or not settings.GOOGLE_MAPS_API_KEY.strip():
        raise HTTPException(status_code=500, detail='AI 코스 생성 설정을 확인할 수 없습니다.')
    try:
        async with asyncio.timeout(min(1., max(.001, deadline - asyncio.get_running_loop().time()))):
            await CourseHistory().ensure_available()
    except (OSError, sqlite3.Error, TimeoutError):
        logger.warning('Course history preflight unavailable; generating with limited duplicate protection')

    async def sse_generator() -> AsyncGenerator[str]:
        queue: asyncio.Queue = asyncio.Queue(maxsize=8)
        finished = object()
        failure_event = ('progress', {
            'step': 'GENERATING_ROUTE', 'message': progress_message(request.language, 'failure'),
        })

        async def produce() -> None:
            mark_stage("initialize_graph")
            try:
                async with aclosing(stream_course_generation(request, deadline=deadline)) as source:
                    async for item in source:
                        await queue.put(item)
            except asyncio.CancelledError:
                raise
            except Exception as error:  # noqa: BLE001 - sanitize the provider boundary
                if isinstance(error, CourseGenerationError):
                    record_request_failure(
                        error, reason=str(error), failure_code=error.code, missing_slots=error.missing_slots,
                    )
                elif isinstance(error, MapsProviderError):
                    record_request_failure(
                        error, failure_code=f'maps_{error.kind}', provider_status=error.status_code,
                    )
                elif isinstance(error, APIStatusError):
                    record_request_failure(error, provider_status=error.status_code)
                else:
                    record_request_failure(error)
                await queue.put(failure_event)
            finally:
                # Wake the reader even on cancellation, without blocking on a
                # full queue. Buffered events drain before QueueShutDown.
                queue.shutdown()

        producer = asyncio.create_task(produce())
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=15)
                except asyncio.QueueShutDown:
                    item = finished
                except TimeoutError:
                    yield ': keep-alive\n\n'
                    continue
                terminal = item is finished or item[0] == 'complete'
                if terminal:
                    # Join before publishing, so closing a completed stream cannot cancel it.
                    try:
                        await producer
                    except asyncio.CancelledError:
                        if asyncio.current_task().cancelling():
                            raise
                        # Internal generation cancellation must close the SSE
                        # response, while client cancellation still propagates.
                        record_request_failure(reason='Course generation cancelled before stream completion', error_type='CancelledError')
                        item = failure_event
                if item is finished:
                    break
                event, payload = item
                if event == 'complete':
                    mark_stage('deliver_course')
                    record_stream_complete()
                yield f'event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n'
                if terminal:
                    break
        finally:
            if not producer.done():
                producer.cancel()
            with suppress(asyncio.CancelledError):
                await producer

    return sse_generator()
