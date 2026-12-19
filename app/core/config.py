import os

from dotenv import load_dotenv

load_dotenv()


class Settings:
    # 내부 통신 인증용 API Key
    INTERNAL_API_KEY: str = os.getenv("INTERNAL_API_KEY", "default_internal_secret_key")

    # Gemini API Key
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

    # 취향 분석과 코스 생성은 모델을 따로 선택하고 추론 수준은 공유합니다.
    GEMINI_MODEL_NAME: str = os.getenv("GEMINI_MODEL_NAME", "").strip() or "gemini-4-hydrogen"
    COURSE_GEMINI_MODEL_NAME: str = os.getenv("COURSE_GEMINI_MODEL_NAME", "").strip() or "gemini-3.8-flash"
    GEMINI_THINKING_LEVEL: str = os.getenv("GEMINI_THINKING_LEVEL", "").strip() or "low"

    # Server-only Calling credentials; Gemini routing is configured in ABTO.
    ABTO_CALLING_KEY: str = os.getenv("ABTO_CALLING_KEY", "")
    ABTO_GATEWAY_BASE_URL: str = os.getenv(
        "ABTO_GATEWAY_BASE_URL", "https://gateway.abto.app/v1"
    )

    # Google Places Text Search API key
    GOOGLE_MAPS_API_KEY: str = os.getenv("GOOGLE_MAPS_API_KEY", "")

    # Server-side quote conditions: one adult, one room, prices in KRW.
    # Existing deployment setting for the local travel cost baseline.
    MYREALTRIP_ADULTS: int = int(os.getenv("MYREALTRIP_ADULTS", "1"))

    # 로깅 레벨 (DEV: DEBUG, PROD: INFO)
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    # Internal pipeline controls; public API schemas remain unchanged.
    COURSE_HISTORY_PATH: str = os.getenv(
        "COURSE_HISTORY_PATH", ".data/course_history.sqlite3"
    )
    COURSE_TIMEOUT_SECONDS: float = float(os.getenv("COURSE_TIMEOUT_SECONDS", "300"))
    COURSE_MAPS_CONCURRENCY: int = int(os.getenv("COURSE_MAPS_CONCURRENCY", "6"))
    TASTE_ANALYSIS_TIMEOUT_SECONDS: float = float(
        os.getenv("TASTE_ANALYSIS_TIMEOUT_SECONDS", "60")
    )


settings = Settings()
