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
취향 분석과 코스 생성의 모든 Gemini 요청은 `GEMINI_MODEL_NAME`과 `GEMINI_THINKING_LEVEL`을 공유합니다.
기본값은 각각 `gemini-4-hydrogen`과 `low`이며, 변경한 설정은 서버를 재시작하면 적용됩니다.

```bash
uv run python -m app.main
```

- 서버: [http://127.0.0.1:8000](http://127.0.0.1:8000)
- API 문서: [Swagger UI](http://127.0.0.1:8000/docs)

## 사진 기반 취향 요약

첫 번째 Gemini 호출은 방문 통계로 취향 점수를 산정하고 서버가 근거를 검증합니다.
두 번째 호출에는 관심사 후보와 최대 20곳의 시설 유형, 방문 횟수와 일수, 업종과 일치하는
장소명 단서를 보냅니다. 예를 들어 카페 이름에 ‘로스터리’가 있으면 그 단어만 추립니다.
요약 입력에는 상호명 원문, 주소, 사진 ID, 촬영 시각을 포함하지 않습니다.

Gemini는 후보 중 세 항목을 골라 순서와 한국어 이름을 정합니다. 서버는 유형 코드에 맞는
점수를 연결합니다. 관심사가 세 개 미만이면 재방문 경향이나 실제 여행 기록으로 부족한 칸을 채웁니다.
촬영 시간대와 지역 분포는 화면의 취향 유형으로 사용하지 않습니다.

### 추천 여행지 검증

`app/data/locations/`에는 BE가 생성한 국가·도시 TSV 두 개가 들어 있습니다.
추천의 국가와 도시를 같은 지역 안에서 등록된 한국어·영어 정식명으로 확인합니다.
예를 들어 `Taiwan / Taipei`는 `대만 / 타이베이`로 반환합니다. 접두어와 타국 동명 도시로 추정하지 않습니다.

첫 추천이 등록되지 않은 조합일 때만 관심사와 검증된 후보를 보내 도시와 추천 이유를 한 번 더 요청합니다.
추가 요청은 총 분석 기한 안에서 최대 8초로 제한하고 완료 처리에 1초를 남깁니다.
시간이 부족하거나 재추천이 유효하지 않으면 관심사에 맞는 등록 도시와 준비된 이유를 사용합니다.
해당 관심사가 없으면 서울을 일반 여행지로 소개합니다. 첫 요약의 소개·해시태그·유형과 취향 점수는 유지합니다.

BE에서 여행지를 갱신하면 다음 명령으로 같은 버전을 반영합니다. 기본 경로는 형제 디렉터리
`../Yeolo-BE/src/main/resources/data/locations`이며 `--source`로 바꿀 수 있습니다.
BE를 먼저 배포하고 여행지 적재를 확인한 뒤 AI를 배포합니다. 실행 중 BE의 DB나 지도 API를 조회하지 않습니다.

```bash
python3 scripts/sync_destinations.py
python3 scripts/sync_destinations.py --check
bash .agents/hooks/test.sh -- tests/test_destinations.py
```

지명과 인구는 [GeoNames](https://www.geonames.org/)의 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 데이터에서 선별했습니다.
국가 이름과 통화 정보는 [Unicode CLDR](https://github.com/unicode-org/cldr-json)에서, 일부 한국어 지명은 [Wikidata](https://www.wikidata.org/)에서 가져왔습니다.
여행지 표기는 서비스에 맞춰 보정했습니다.

## 여행 코스 생성

API-AI-2의 코스 생성 완료 응답에서 Google 장소 ID는 `itinerary.days[].stops[].place.placeId`로 반환합니다.
Google Maps에는 Text Search의 `places.id`만 요청합니다. 코스에는 방문 순서와 체류 시간, 일정용 장소 분류를 담습니다.
일반 장소는 `name`에 일차별 동네, 거점 도시, 광역 지역과 국가를 있는 만큼 붙여 검색합니다. 동네는 검색어에 포함되지만 좌표로 검색 범위를 제한하지 않습니다.
식당과 카페는 `display_name`이 유효하고 검색명과 다르면 두 이름을 병렬 검색합니다. 점심·저녁은 `FOOD`일 때 `restaurant`, `CAFE`일 때 `cafe` 유형으로 엄격히 제한합니다.
양쪽의 첫 ID가 일치하면 채택하고, 두 검색의 1위 중 하나만 상대편 상위 3위에 포함되면 해당 ID를 인정합니다. 한쪽만 결과가 있으면 예비 후보로 두고 현지명 검색을 우선합니다. 통신 오류는 빈 검색 결과로 취급하지 않습니다. 서로 다른 지점이 유력하거나 양쪽에 결과가 있는데 공통 후보가 없으면 제외합니다. 점심·저녁 이외의 두 이름 검색에는 기존의 첫 ID 일치 조건을 유지합니다.
숙소는 `name`으로 검색하고 공항은 `name`과 IATA 코드의 첫 검색 결과가 일치해야 합니다. 두 검색 모두 일차별 동네를 붙이지 않습니다. 코스의 `place.placeName`에는 `display_name`을 담고, 표시명이 없거나 유효하지 않으면 `name`을 사용합니다.
일반 장소 후보는 `FOOD`, `CAFE`, `SPOT`, `CULTURE`, `NATURE`, `ACTIVITY`, `NIGHTLIFE`만 허용합니다. 첫 요청은 하루 11~12곳으로, 명소 5곳 이상과 점심·저녁 각 3곳을 제안받습니다. 필수 명소 3곳은 `SPOT`, `CULTURE`, `NATURE`, `ACTIVITY`로 구성합니다.
식사 카페는 모델이 구체적인 주식 메뉴(`meal_menu`)를 제시해야 하며 일반적인 음료·디저트 표기는 제외합니다. 양쪽 이름으로 확인된 후보를 단일 검색 예비 후보보다 우선하고, 같은 신뢰도 그룹에서 저녁은 일반 음식점을 먼저 고릅니다. 이후 장소별 원화 추정액(`cost`)을 사용해 예산 초과액을 비교합니다. 메뉴는 내부 판단용이며 응답에 담지 않습니다. ID 전용 검색으로 실제 메뉴와 영업 여부는 확인할 수 없습니다.

이미 확정한 장소와 완성된 날짜를 유지하고, 누락된 역할만 날짜별로 묶어 요청합니다. 전체 후보 생성은 최대 3회차이며 새 회차를 시작하려면 후보 생성 10초와 마무리 2초가 남아 있어야 합니다.

- 식사 1차 보충에는 지정 동네 내에서 끼니별 새 후보 3곳을 요청합니다.
- 2차에는 같은 거점 도시 내 동선이 가까운 인접 동네까지 허용해 끼니별 4곳을 요청합니다. 이때 식사 검색어에서만 원래 동네를 빼고 거점 도시·광역 지역·국가를 유지합니다. 실제 거리는 검증하지 않습니다.
- 이전 회차에서 확정적으로 탈락한 장소의 검색명과 표시명을 날짜별로 누적해 재제안을 거릅니다. 일시적 조회 실패에는 다시 검증할 기회를 줍니다. 식사 보충은 회차당 모델을 한 번만 호출합니다. 식사 보충 외의 후보 요청은 일시적인 통신 오류나 429·5xx 응답에 한 번 더 시도할 수 있습니다.

날짜별 후보를 생성하기 전에 Gemini가 한 번의 호출로 거점 도시와 방문 동네를 정합니다. 모든 날짜의 병렬 호출과 재시도가 같은 계획을 사용합니다. 동네 계획을 얻지 못하면 목적지 도시를 거점으로 사용합니다.

SQLite에는 사용자·국가·도시별로 최근 14일 동안 생성한 코스를 최대 5개까지 기록합니다. 같은 장소 ID 조합을 다시 생성해도 보관 기간은 연장되지 않습니다. 전체 DB는 최대 10,000개 코스를 유지합니다.
과거 장소 ID는 서버에서 중복을 비교할 때만 사용합니다. 최초 거점 계획에만 최근 추천 동네를 중복 없이 최대 5개 전달합니다. 일차별 후보 생성과 보충에는 이번 여행의 계획을 전달합니다.

코스의 추천 이유(`reason`)와 방문 팁(`memo`)은 각각 사실 근거를 검토합니다. 일반적인 방문 행동이나 조건부 확인 안내는 허용하고, 한쪽이 실패해도 승인된 다른 문구는 유지합니다. 작성·검토 실패 시 해당 필드는 빈 문자열일 수 있습니다.

날짜별 후보 생성에서 숙박일의 숙소와 항공 여행의 도착·출발 공항을 함께 제안합니다. 숙소는 여러 날에 재사용할 수 있고 도착·출발 공항은 서로 다를 수 있습니다. 확인된 장소 ID를 첫날 시작, 마지막 날 끝 또는 숙박일 마지막에 반영합니다. 같은 날짜별 후보 호출에서 편도 이동비와 1박 숙박비도 각각 추정합니다. 확보한 추정액은 총액에 한 번씩 포함하며, 추정하지 못한 항목은 진행 메시지에서 안내합니다.

## CI와 배포

[Validate](.github/workflows/validate.yml)는 PR을 열거나 업데이트할 때, `dev` 또는 `main`에 푸시할 때 실행됩니다. GitHub Actions에서 수동으로 검증할 수도 있습니다.

[Deploy production](.github/workflows/deploy-production.yml)은 `main` 푸시에서 실행됩니다.
GitHub API로 해당 커밋이 같은 저장소의 `dev` → `main` PR 머지 결과인지 확인합니다.
일치할 때만 병합 결과를 다시 검증하고 Linux amd64 이미지를 GHCR에 올립니다. 서울 Lightsail의 `ai`만 이미지
다이제스트로 교체합니다. dev 푸시, main 직접 푸시, 다른 브랜치의 PR과 미병합 종료는 자동 배포하지 않습니다.

GitHub **Actions → Deploy production → Run workflow**에서 `main`을 선택합니다.

- `check`는 OIDC와 SSM 문서의 Docker·터널 상태를 확인합니다. 이미지와 설정은 변경하지 않습니다.
- `prepare`는 해당 컨테이너가 없는 최초 설치에서 이미지와 환경 파일만 준비합니다. 자동 배포에서도 DB와 대상 컨테이너가 모두 없으면 준비만 하고 안내를 남깁니다.
- `deploy`는 현재 main을 다시 빌드하고 GitHub `production` 변경값을 반영합니다. DB가 healthy여야 하고 BE는 AI 상태도 확인합니다. 환경 변수만 바꿔도 이 모드로 반영할 수 있습니다.

환경별 AWS 역할과 전용 SSM 문서는 GitHub `production`에서 관리합니다. 이미지 게시와 배포 권한은 분리됩니다.
GHCR 패키지 생성과 해당 저장소의 Actions 읽기·쓰기가 허용돼야 합니다. 배포 작업의 단기 읽기 토큰과
설정은 SSM SecureString으로 전달합니다. 개인 토큰이나 AWS 장기 액세스 키를 등록할 필요가 없습니다.
실행 실패 시 Actions에 표시된 명령 ID로 서울 리전의 Systems Manager → Run Command에서 확인합니다.

### 운영 LangSmith 추적

GitHub `production`의 Environment secrets에 `LANGSMITH_API_KEY`를 등록합니다.
Environment variables에는 `LANGSMITH_TRACING=true`, `LANGSMITH_PROJECT=yeolo-ai-prod`,
`LANGSMITH_ENDPOINT=https://api.smith.langchain.com`을 설정합니다. 미국 외 리전은 해당 워크스페이스의
API 주소를 사용합니다. 기존 `LANGCHAIN_TRACING_V2`는 SDK에서 우선 적용되므로 운영 설정에서 제외합니다.

운영 입력·출력·메타데이터를 숨기도록 `LANGSMITH_HIDE_INPUTS`, `LANGSMITH_HIDE_OUTPUTS`,
`LANGSMITH_HIDE_METADATA`의 기본값은 모두 `true`입니다. 추적이 꺼져 있으면 키를 컨테이너에 전달하지 않습니다.
키가 없으면 경고를 남기고 추적을 끈 채 배포합니다. 머지 후 키를 추가했다면 위의 `deploy` 모드로 다시 배포하세요.

## CloudWatch 요청 로그

애플리케이션은 표준 출력으로 한 줄짜리 JSON 로그를 기록합니다. EKS에서는
[CloudWatch Observability/Fluent Bit 수집 설정](https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/Container-Insights-EKS-logs.html)이
AI 컨테이너의 stdout을 CloudWatch Logs로 전달해야 합니다. 이 저장소에는 클러스터 로그 수집기 설정이 포함되어 있지 않습니다.
기본 Container Insights 구성의 애플리케이션 로그 그룹은 `/aws/containerinsights/<cluster-name>/application`입니다.

`LOG_LEVEL=INFO`에서 요청이 끝나면 `event=request_completed`를 한 번 기록합니다.
`service=yeolo-ai`로 같은 로그 그룹의 다른 서비스와 구분합니다.
응답 헤더 `X-Request-ID`와 같은 `request_id`로 그래프와 외부 API 진단 로그를 연결합니다.
정상 헬스체크(`/`, `/health`, `/healthz`)는 집계에서 생략합니다.

| 필드 | 의미 |
| --- | --- |
| `operation`, `stage` | `course_generation` 또는 `taste_analysis`와 마지막 처리 단계 |
| `method`, `path`, `duration_ms` | 요청 메서드, 쿼리 문자열을 제외한 경로, 스트림 전송까지 걸린 시간 |
| `status_code`, `error_status`, `provider_status` | 실제 HTTP 상태, 실패 시 내부 상태, 확인된 외부 API 상태 |
| `outcome`, `failure_code` | 최종 성공 또는 실패, 실패를 집계하는 코드 |
| `failure_reason`, `error_type`, `exception` | 실패 설명과 예외 유형, 예외 발생 시 호출 위치와 원인 체인 |
| `draft_round`, `missing_slots` | 1부터 시작하는 후보 생성 회차, 방문지 확보 실패 시 일차별 부족한 장소 수 |

SSE는 `complete` 이벤트와 전송이 모두 끝나야 성공입니다. 예를 들어 2일차 저녁 식당을 두 번 보충한 뒤에도
확인하지 못하면 `status_code=200`, `error_status=500`, `stage=after_places`,
`failure_code=meal_refill_exhausted`, `missing_slots=[{"day":2,"dinner":1}]`로 남습니다.
`maps_unauthorized`는 지도 인증 실패, `insufficient_places`는 필수 장소 부족을 뜻합니다.
취향 분석은 `analyze_profile`과 `generate_summary`로 구분합니다.
두 기능의 요청 요약은 인증 헤더나 요청 본문을 기록하지 않고, 예외 스택에는 외부 응답 원문 대신 예외 유형과 호출 위치를 남깁니다.

### 식사 검증과 Lightsail 오류 요약

`meal_verification_summary`는 검증한 끼니별로 일차(`day`), 식사(`meal`), 회차(`draft_round`), 후보·채택 가능·예비·탈락 수, `maps_requests`, `match_counts`, `selected_match`, `next_action`을 기록합니다. 예비 수는 채택 가능 수에 포함됩니다. 공유된 지도 요청은 실제 전송한 슬롯에만 집계합니다.
한쪽 검색에서만 결과가 없으면 `missing_labels`에 기록하고, 탈락 사유와 구분합니다. `rejection_reasons`에서 양쪽 결과 없음(`both_names_not_found`), ID 불일치(`place_id_mismatch`), 불명확한 결과(`ambiguous_match`), ID 중복(`duplicate_place_id`), 재제안(`repeated_candidate`), 식사 유형·메뉴 부적합(`invalid_meal_category`), 지도 시간 초과 및 API 오류를 구분합니다. 모델 호출 실패(`draft_failed`)와 후보 없음(`no_candidate`)은 탈락 후보 수에 더하지 않습니다.
실패 시 `request_completed.meal_rejections`는 최종적으로 비어 있는 끼니의 회차별 사유만 합산합니다. 장소명·메뉴·장소 ID는 이 로그에 넣지 않습니다.

Lightsail의 `/yeolo/prod/errors`는 별도 수집기가 만든 1분 요약입니다. AI 컨테이너 배포와 별도로 [수집기 패치](scripts/cloudwatch_errors.patch)를 서버로 전달하고 아래처럼 적용합니다. 기존 파일과 문맥이 일치할 때만 적용하고, 롤백 시 동일 패치에 `-R`을 사용합니다.

```sh
cd /opt/yeolo/scripts
patch --dry-run -F 0 -p1 < /path/to/cloudwatch_errors.patch && patch -F 0 -p1 < /path/to/cloudwatch_errors.patch
```

패치 후 `yeolo_errors`의 `latest`와 `ai.samples`에서 `draft_round`, `total_days`, `missing_slots`(최대 3일), `meal_rejections`를 확인합니다. 수집기는 허용한 정수와 사유 코드만 전달합니다. 개별 회차의 자세한 내용은 AI 컨테이너 원본 로그에서 동일한 `request_id`로 조회합니다.

### CloudWatch Logs Insights에서 실패 추적

배포 후 AI 컨테이너 로그 그룹에서 아래 쿼리를 실행합니다. 공통 필터에 `and operation = "course_generation"`을 추가하면 코스만 볼 수 있습니다.
입력 오류 등 4xx까지 보려면 `error_status >= 500` 조건을 제거합니다.

```text
fields @timestamp, request_id, operation, stage, failure_code, status_code, error_status, provider_status, draft_round, duration_ms, failure_reason, @message
| filter service = "yeolo-ai" and event = "request_completed" and outcome = "failure" and error_status >= 500
| sort @timestamp desc
| limit 100
```

특정 요청의 응답 헤더 또는 위 결과의 ID로 전체 흐름을 조회합니다.

```text
fields @timestamp, level, event, stage, draft_round, day, attempt, provider_status, @message
| filter service = "yeolo-ai" and request_id = "여기에-요청-ID-입력"
| sort @timestamp asc
```

- `course_area_fallback`은 동네 계획을 얻지 못해 도시 단위 검색을 사용한 이유를 보여 줍니다.
- `course_draft_failed`는 일차(`day`)와 해당 회차 안의 시도 번호(`attempt`), 외부 오류 유형을 기록합니다.
- `course_lookup_failures`는 이번 회차의 지도 검색 실패 건수를 원인별로, `course_maps_summary`는 요청 전체의 지도 호출 수와 통신·응답 처리 오류 수를 기록합니다. 검색 결과가 빈 경우에도 HTTP 요청 자체는 성공할 수 있습니다.

중간 실패 후 복구된 요청을 중복 집계하지 않도록 최종 요약으로만 5분별 코스 실패 추이를 확인합니다.

```text
filter service = "yeolo-ai" and operation = "course_generation" and event = "request_completed" and outcome = "failure" and error_status >= 500
| stats count(*) as failures by bin(5m), stage, failure_code
```

Fluent Bit이 JSON을 문자열 `log`에 넣는다면 [jsonParse](https://docs.aws.amazon.com/AmazonCloudWatch/latest/logs/CWL_QuerySyntax-operations-functions.html)를 사용합니다.

```text
fields jsonParse(log) as ai
| filter ai.service = "yeolo-ai" and ai.event = "request_completed" and ai.outcome = "failure"
| display @timestamp, ai.operation, ai.request_id, ai.stage, ai.failure_code, ai.error_status, log
| sort @timestamp desc
```

### 코스 생성 실패 알림 예시

최상위 JSON 필드로 수집되는 로그 그룹에서 [CloudWatch 지표 필터](https://docs.aws.amazon.com/AmazonCloudWatch/latest/logs/FilterAndPatternSyntax.html)를 구성할 때 아래 패턴을 사용합니다.
`log` 안에 문자열로 저장되면 먼저 수집기에서 JSON을 파싱하고 실제 로그 샘플로 필터를 테스트합니다.

```text
{ ($.service = "yeolo-ai") && ($.operation = "course_generation") && ($.event = "request_completed") && ($.outcome = "failure") && ($.error_status >= 500) }
```

예를 들어 지표 `Yeolo/AI`의 `CourseGenerationFailures`에 일치 건당 1을 기록하고, 5분간 합계가 1 이상이면 경보를 보내도록 설정할 수 있습니다.
취소 및 전송 중단도 포함하므로 운영 상황에 맞춰 임계값을 조정합니다. 수집기와 지표 필터, 경보 및 알림 대상은 배포 환경에서 별도로 설정합니다.
프로세스 강제 종료처럼 최종 로그를 남길 수 없는 경우에는 컨테이너 재시작·종료 원인도 확인합니다.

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
