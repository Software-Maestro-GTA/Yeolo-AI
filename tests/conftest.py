"""Keep unit tests independent of provider credentials and external networks."""

import io
import logging
import os

import pytest

from app.core.config import settings
from app.core.llm import get_abto
from app.core.logger import JsonLogFormatter


@pytest.fixture(autouse=True)
def offline_calling_configuration(mocker):
    """Never use local Calling/provider credentials or cached clients in tests."""
    mocker.patch.object(settings, 'ABTO_CALLING_KEY', 'ck-abto-offline')
    mocker.patch.object(settings, 'ABTO_GATEWAY_BASE_URL', 'https://gateway.abto.app/v1')
    mocker.patch.object(settings, 'GEMINI_API_KEY', 'offline-gemini-key')
    mocker.patch.object(settings, 'GEMINI_MODEL_NAME', 'gemini-4-hydrogen')
    mocker.patch.object(settings, 'COURSE_GEMINI_MODEL_NAME', 'gemini-3.8-flash')
    mocker.patch.object(settings, 'GEMINI_THINKING_LEVEL', 'low')
    mocker.patch.object(settings, 'MYREALTRIP_ADULTS', 1)
    get_abto.cache_clear()
    yield
    get_abto.cache_clear()


@pytest.fixture(autouse=True)
def forbid_live_http(mocker):
    """ASGI and MockTransport remain available; real HTTP transports must not run."""
    mocker.patch.dict(os.environ, {'LANGSMITH_TRACING': 'false', 'LANGCHAIN_TRACING_V2': 'false'})
    mocker.patch(
        'httpx.AsyncHTTPTransport.handle_async_request',
        side_effect=AssertionError('Live HTTP is forbidden in unit tests'),
    )
    mocker.patch(
        'httpx.HTTPTransport.handle_request',
        side_effect=AssertionError('Live HTTP is forbidden in unit tests'),
    )
    mocker.patch(
        'httpx2.AsyncHTTPTransport.handle_async_request',
        side_effect=AssertionError('Live HTTP is forbidden in unit tests'),
    )
    mocker.patch(
        'httpx2.HTTPTransport.handle_request',
        side_effect=AssertionError('Live HTTP is forbidden in unit tests'),
    )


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
