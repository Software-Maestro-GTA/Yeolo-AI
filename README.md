# Yeolo-AI

제로터치 초개인화 여행 플랫폼 **여로**의 AI 서버입니다. FastAPI와 LangChain/LangGraph로 취향 분석과 여행 코스 생성을 제공합니다.

## 개발 환경

- Python 3.14 이상
- [uv](https://astral.sh/uv)

## 설치 및 실행

```bash
uv sync --locked
```

[$.env]($.env)을 참고해 `.env`를 설정한 뒤 서버를 실행합니다.

```bash
uv run python -m app.main
```

- 서버: [http://127.0.0.1:8000](http://127.0.0.1:8000)
- API 문서: [Swagger UI](http://127.0.0.1:8000/docs)

API-AI-2의 코스 생성 완료 응답에서 Google 장소 ID는 `itinerary.days[].stops[].place.placeId`로 반환합니다.
Google Maps에는 Text Search의 `places.id`만 요청합니다. 코스에는 방문 순서와 체류 시간, 일정용 장소 분류를 담습니다.
장소 검색과 계획에는 BE가 전달한 국가명과 도시명을 사용합니다.
이미 선택한 장소와 완성된 날짜를 유지하고, 부족한 날짜의 식사·명소 후보만 보충합니다.
날짜별 후보를 생성하기 전에 Gemini가 한 번의 호출로 거점 도시와 방문 동네를 정합니다. 모든 날짜의 병렬 호출과 재시도가 같은 계획을 사용합니다. 동네 계획을 얻지 못하면 목적지 도시를 거점으로 사용합니다.

코스의 추천 이유(`reason`)와 방문 팁(`memo`)은 각각 사실 근거를 검토합니다. 일반적인 방문 행동이나 조건부 확인 안내는 허용하고, 한쪽이 실패해도 승인된 다른 문구는 유지합니다. 작성·검토 실패 시 해당 필드는 빈 문자열일 수 있습니다.

날짜별 후보 생성에서 숙박일의 숙소와 항공 여행의 도착·출발 공항을 함께 제안합니다. 숙소는 여러 날에 재사용할 수 있고 도착·출발 공항은 서로 다를 수 있습니다. 확인된 장소 ID를 첫날 시작, 마지막 날 끝 또는 숙박일 마지막에 반영합니다. 같은 날짜별 후보 호출에서 편도 이동비와 1박 숙박비도 각각 추정합니다. 확보한 추정액은 총액에 한 번씩 포함하며, 추정하지 못한 항목은 진행 메시지에서 안내합니다.

## CI와 배포

[Validate](.github/workflows/validate.yml)는 PR을 열거나 업데이트할 때, `dev` 또는 `main`에 푸시할 때 실행됩니다. GitHub Actions에서 수동으로 검증할 수도 있습니다.

개발과 테스트는 로컬에서 진행하며 별도 dev 서버는 운영하지 않습니다. Oracle Cloud에 prod 서버를 구축할 때까지 서버 배포는 중단합니다. [기존 AWS prod 설정](.github/disabled/aws-prod.yml.disabled)은 참고용으로만 보관하며 GitHub Actions에서 실행되지 않습니다.

## CloudWatch 요청 로그

애플리케이션은 표준 출력으로 한 줄짜리 JSON 로그를 기록합니다. EKS에서는
[CloudWatch Observability/Fluent Bit 수집 설정](https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/Container-Insights-EKS-logs.html)이
AI 컨테이너의 stdout을 CloudWatch Logs로 전달해야 합니다. 이 저장소에는 클러스터 로그 수집기 설정이 포함되어 있지 않습니다.
기본 Container Insights 구성의 애플리케이션 로그 그룹은 `/aws/containerinsights/<cluster-name>/application`입니다.

`LOG_LEVEL=INFO`에서 요청 종료 시 `event=request_completed` 로그가 한 번 기록됩니다.
`request_id`는 응답의 `X-Request-ID` 헤더와 같으며, 처리 중 발생한 애플리케이션 로그에도 연결됩니다.
정상 헬스체크(`/`, `/health`, `/healthz`)의 요청 요약은 생략합니다.

| 필드 | 내용 |
| --- | --- |
| `method`, `path` | HTTP 메서드와 요청 경로(쿼리 문자열 제외) |
| `status_code` | 실제 HTTP 응답 상태 코드 |
| `duration_ms` | 스트림 전송을 포함한 전체 처리 시간 |
| `outcome` | `success` 또는 `failure` |
| `failure_reason`, `error_type` | 실패 사유와 유형(성공 시 null) |
| `exception` | 예외 발생 시 원인 체인과 스택 트레이스 |

일반 응답은 HTTP 400 이상을 실패로 기록합니다. SSE는 `complete` 이벤트와 응답 전송이 완료되어야 성공이며,
HTTP 200이어도 생성 실패·취소·`complete` 없는 종료는 `outcome=failure`로 기록합니다.
클라이언트 오류는 WARNING, 서버·스트림 오류는 ERROR, 성공은 INFO로 기록합니다.
내부 예외 정보는 서버 로그에 남기며 기존 HTTP/SSE 응답 형식은 유지합니다.
요청 요약에는 요청 본문과 인증 헤더를 기록하지 않습니다.

CloudWatch Logs Insights에서 AI 애플리케이션 로그를 선택하고 다음 쿼리로 실패를 확인합니다.

```text
fields @timestamp, request_id, method, path, status_code, duration_ms, failure_reason, error_type
| filter event = "request_completed" and outcome = "failure"
| sort @timestamp desc
| limit 100
```

Fluent Bit이 JSON 문자열을 `log` 필드에 보관하는 구성에서는 먼저 `fields jsonParse(log) as appLog`를 추가하고
위 필드를 `appLog.event`, `appLog.outcome` 등으로 조회합니다. 특정 요청의 관련 로그는 `request_id`로 검색합니다.
SSE 실패는 HTTP 상태만으로 구분할 수 없으므로 실패 집계·알림에서도 `outcome`을 사용합니다.

## 테스트

```bash
# 전체 검증
bash .agents/hooks/test.sh

# 선택 검증
bash .agents/hooks/test.sh -- tests/test_gemini_parameters.py
```

## 프로젝트 구조

```text
app/
├── main.py      # FastAPI 진입점
├── api/         # API 라우터
├── agent/       # LLM 체인·프롬프트·LangGraph
├── core/        # 설정·로깅·모델 연동
├── schemas/     # 요청·응답 모델
└── services/    # 비즈니스 로직
tests/           # 테스트
.agents/         # 개발 지침·검증 훅
```

개발 규칙은 [AGENTS.md](AGENTS.md), 검증 도구 상세는 [하네스 운영 문서](.agents/AGENTS.md)를 참고하세요.
