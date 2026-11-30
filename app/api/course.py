import logging

from fastapi import APIRouter, Header, HTTPException, status
from fastapi.responses import JSONResponse, StreamingResponse

from app.core.config import settings
from app.core.request_logging import record_request_failure
from app.schemas.course import CourseRequestSchema
from app.services.course_service import generate_course_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/internal/ai", tags=["Course Generation"])


@router.post("/courses")
async def generate_course_api(
    request: CourseRequestSchema,
    x_internal_api_key: str = Header(None, alias="X-Internal-Api-Key"),
):
    """
    성향 프로필 및 여행 제약 조건을 기반으로 개인 맞춤형 여행 코스를 생성하여 SSE 스트림으로 반환합니다.
    """
    # 1. 인증 헤더 검증
    if not x_internal_api_key or x_internal_api_key != settings.INTERNAL_API_KEY:
        logger.warning(f"Unauthorized access attempt to /internal/ai/courses for userId: {request.userId}")
        return JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            content={"status": 401, "message": "내부 인증 실패", "data": None},
        )

    logger.info(
        f"Course generation request received for userId: {request.userId}, "
        f"Destination: {request.tripCondition.destinationCountry}/{request.tripCondition.destinationCity}, "
        f"TotalDays: {request.tripCondition.totalDays}"
    )

    try:
        # 코스 생성 비동기 처리 및 SSE generator 획득
        sse_generator = await generate_course_service(request)
        return StreamingResponse(
            sse_generator, media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        )
    except HTTPException as e:
        record_request_failure(e, reason=str(e.detail), status_code=e.status_code)
        logger.warning(f"Course generation HTTP exception for userId: {request.userId} -> Code {e.status_code}: {e.detail}")
        return JSONResponse(
            status_code=e.status_code,
            content={"status": e.status_code, "message": e.detail, "data": None},
        )
    except Exception as error:  # noqa: BLE001 - preserve a sanitized HTTP boundary
        record_request_failure(error)
        return JSONResponse(
            status_code=500,
            content={"status": 500, "message": "AI 코스 생성 중 오류가 발생했습니다.", "data": None},
        )
