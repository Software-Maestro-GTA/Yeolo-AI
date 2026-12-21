"""Internal API-AI-1 route with analysis/summary SSE events and sanitized errors."""

import json
import logging

from fastapi import APIRouter, Header, HTTPException, status
from fastapi.responses import JSONResponse, StreamingResponse

from app.core.config import settings
from app.core.request_logging import record_request_failure, record_stream_complete
from app.schemas.behavior import BehaviorAnalysisRequest
from app.services.behavior_service import (
    ANALYSIS_ERROR_MESSAGE,
    ANALYSIS_TIMEOUT_MESSAGE,
    analyze_behavior_stream,
    validate_behavior_configuration,
)
from app.services.behavior_statistics import build_behavior_statistics
from app.services.taste_summary import (
    InsufficientTasteEvidenceError,
    validate_taste_evidence,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/internal/ai/taste-profile", tags=["Taste Profile"])


@router.post("/analysis", response_model=None)
@router.post("/behavior", response_model=None)
async def analyze_behavior_api(
    request: BehaviorAnalysisRequest,
    x_internal_api_key: str = Header(..., alias="X-Internal-Api-Key"),
    _accept_language: str = Header(default="ko", alias="Accept-Language"),
) -> JSONResponse | StreamingResponse:
    """전처리된 이미지 메타데이터 리스트를 기반으로 사용자의 여행 성향(Taste Profile)을 추출하여 SSE 스트림으로 반환합니다. (API-AI-1)"""
    # 1. 인증 헤더 검증
    if x_internal_api_key != settings.INTERNAL_API_KEY:
        return JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            content={"status": 401, "message": "내부 인증 실패", "data": None},
        )

    # 2. 데이터 유효성 검사 (데이터 부족 예외 처리)
    statistics = build_behavior_statistics(request.items)
    if not statistics["validPhotoCount"]:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "status": 400,
                "message": "분석 가능한 전처리 메타데이터가 부족합니다.",
                "data": None,
            },
        )

    try:
        validate_taste_evidence(statistics)
        validate_behavior_configuration()
    except InsufficientTasteEvidenceError as error:
        record_request_failure(error, status_code=400)
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"status": 400, "message": str(error), "data": None},
        )
    except HTTPException as error:
        record_request_failure(error, reason=str(error.detail), status_code=error.status_code)
        return JSONResponse(
            status_code=error.status_code,
            content={"status": error.status_code, "message": error.detail, "data": None},
        )

    logger.info("Taste analysis started", extra={"event": "request_started"})

    # 3. SSE 비동기 스트리밍 발생
    async def sse_generator():
        try:
            async for event in analyze_behavior_stream(request):
                if event['event'] == 'complete':
                    record_stream_complete()
                # SSE 포맷 규격에 맞추어 \n\n으로 이벤트를 구분하여 반환
                yield f"event: {event['event']}\ndata: {json.dumps(event['data'], ensure_ascii=False)}\n\n"
        except InsufficientTasteEvidenceError as error:
            record_request_failure(error, status_code=400)
            error_data = {"status": 400, "message": str(error)}
            yield f"event: error\ndata: {json.dumps(error_data, ensure_ascii=False)}\n\n"
        except HTTPException as e:
            message = e.detail
            if e.status_code >= 500:
                message = ANALYSIS_TIMEOUT_MESSAGE if e.detail == ANALYSIS_TIMEOUT_MESSAGE else ANALYSIS_ERROR_MESSAGE
            cause = e.__cause__
            record_request_failure(
                e, reason=message, status_code=e.status_code,
                failure_code=type(cause).__name__ if cause else None,
            )
            error_data = {"status": e.status_code, "message": message}
            yield f"event: error\ndata: {json.dumps(error_data, ensure_ascii=False)}\n\n"
        except Exception as error:  # noqa: BLE001 - report sanitized stream failures once
            record_request_failure(error)
            error_data = {
                "status": 500,
                "message": ANALYSIS_ERROR_MESSAGE,
            }
            yield f"event: error\ndata: {json.dumps(error_data, ensure_ascii=False)}\n\n"

    return StreamingResponse(sse_generator(), media_type="text/event-stream")
