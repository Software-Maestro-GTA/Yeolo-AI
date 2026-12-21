"""Configure API routes, structured request logging and sanitized HTTP errors."""

import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.course import router as course_router
from app.api.taste_profile import router as taste_profile_router
from app.core.logger import setup_logging
from app.core.request_logging import RequestLoggingMiddleware, record_request_failure

# 로깅 환경 초기화
setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(title="Yeolo AI Service", version="1.0.0")
app.add_middleware(RequestLoggingMiddleware)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Return a public validation message and retain field-level diagnostic reasons."""
    if "/courses" in request.url.path:
        message = "코스 생성 조건이 올바르지 않습니다."
    elif "/taste-profile" in request.url.path:
        # 유효 사진 부족은 요청 형식 검증을 통과한 뒤 취향 분석 라우터에서 판정한다.
        message = "전처리 메타데이터 형식이 올바르지 않습니다."
    else:
        message = "전처리 메타데이터 부족/형식 오류"

    record_request_failure(
        reason=str([{'loc': error['loc'], 'type': error['type'], 'msg': error['msg']}
                    for error in exc.errors()]),
        error_type='RequestValidationError', status_code=400,
    )

    return JSONResponse(
        status_code=400,
        content={
            "status": 400,
            "message": message,
            "data": None,
        },
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Record the HTTP failure while hiding internal details from server errors."""
    record_request_failure(exc, reason=str(exc.detail), status_code=exc.status_code)

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "status": exc.status_code,
            "message": "서버 내부 오류가 발생했습니다." if exc.status_code >= 500 else exc.detail,
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """처리되지 않은 모든 서버 내부 예외에 대해 스택 트레이스를 기록하는 로깅 핸들러"""
    logger.exception(
        f"Unhandled Exception on [{request.method}] {request.url.path}"
    )

    return JSONResponse(
        status_code=500,
        content={
            "status": 500,
            "message": "서버 내부 오류가 발생했습니다.",
        },
    )


app.include_router(taste_profile_router)
app.include_router(course_router)


@app.get("/health")
@app.get("/healthz")
@app.get("/")
def health_check():
    return {"status": "ok", "message": "Healthy"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", port=8000, reload=True)
