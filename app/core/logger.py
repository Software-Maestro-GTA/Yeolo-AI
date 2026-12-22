"""Write single-line structured application logs to container stdout."""

import json
import logging
import sys
import traceback
from datetime import UTC, datetime

from app.core.config import settings
from app.core.request_logging import request_outcome


def _safe_traceback(error: BaseException) -> str:
    """Keep frame locations and cause types without SDK messages, notes or source text."""
    lines = ['Traceback (most recent call last):']
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        for frame, line in traceback.walk_tb(error.__traceback__):
            lines.append(f'  {frame.f_code.co_filename}:{line} in {frame.f_code.co_name}')
        lines.append(type(error).__name__)
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    return '\n'.join(lines)


class JsonLogFormatter(logging.Formatter):
    """Serialize log fields and escaped tracebacks for CloudWatch Logs Insights."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            'timestamp': datetime.fromtimestamp(record.created, UTC).isoformat(),
            'service': 'yeolo-ai', 'level': record.levelname, 'logger': record.name, 'message': record.getMessage(),
        }
        outcome = request_outcome.get()
        if outcome is not None:
            payload['request_id'] = outcome.request_id
            if outcome.operation:
                payload.update(operation=outcome.operation, stage=outcome.stage)
                if outcome.draft_round:
                    payload['draft_round'] = outcome.draft_round
        for field in ('event', 'request_id', 'method', 'path', 'status_code', 'duration_ms',
                      'outcome', 'failure_reason', 'error_type', 'operation', 'stage', 'error_status',
                      'failure_code', 'provider_status', 'draft_round', 'missing_slots', 'total_days',
                      'day', 'attempt', 'lookup_failures', 'maps_requests', 'maps_errors',
                      'meal', 'candidate_count', 'accepted_count', 'fallback_count', 'rejected_count',
                      'rejection_reasons', 'match_counts', 'missing_labels', 'selected_match', 'next_action', 'meal_rejections'):
            if field in record.__dict__:
                value = record.__dict__[field]
                if value is not None or field in ('failure_reason', 'error_type'):
                    payload[field] = value
        if record.exc_info:
            if payload.get('operation') and record.exc_info[1] is not None:
                payload['exception'] = _safe_traceback(record.exc_info[1])
            else:
                payload['exception'] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging() -> None:
    """
    애플리케이션 전역 로깅 바인딩 및 핸들러/포맷터 설정 함수.
    표준 출력(sys.stdout)으로 로그를 내보내 AWS CloudWatch Logs 및 컨테이너 로그 수집기와 연동합니다.
    """
    log_level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)

    # 루트 로거 설정
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # 기존 핸들러 중복 방지를 위한 정리
    if root_logger.hasHandlers():
        root_logger.handlers.clear()

    # StreamHandler (sys.stdout) 생성
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    formatter = JsonLogFormatter()
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # Uvicorn 로거 레벨 동기화
    for uvicorn_logger_name in ("uvicorn", "uvicorn.access", "uvicorn.error"):
        uv_logger = logging.getLogger(uvicorn_logger_name)
        uv_logger.setLevel(log_level)

    init_logger = logging.getLogger(__name__)
    init_logger.info(f"Logging initialized with level: {settings.LOG_LEVEL.upper()}")

logger = logging.getLogger(__name__)

