"""Format Korean progress messages for the course generation SSE stream."""

import re
from collections import defaultdict
from typing import Any

PROGRESS_MESSAGES = {
    'anchors': '여행에 함께할 공항과 숙소 후보를 확인하고 있어요.',
    'airports_unavailable': '장소 ID를 확인하지 못한 공항은 일정에서 제외했어요.',
    'lodging_unavailable': '장소 ID를 확인하지 못한 숙소는 일정에서 제외했어요.',
    'prepare': '여행 조건과 최근 코스 이력을 확인하고 있습니다.',
    'plan_areas': '날짜별 거점 도시와 방문 동네를 정하고 있습니다.',
    'draft': '취향에 맞는 장소 후보와 식사 대안을 구성하고 있습니다.',
    'verify_places': '지도에서 표시할 장소 ID를 검색하고 있습니다.',
    'finalize': '확정된 코스의 비용과 중복 여부를 확인하고 있습니다.',
    'generate_place_copy': '장소별 추천 이유와 방문 팁을 작성하고 검토하고 있습니다.',
    'quote_estimated': '예상 경비에 {items} AI 추정액을 포함했습니다.',
    'quote_missing': '{items} 비용 중 추정하지 못한 금액은 예상 경비 합계에서 제외했습니다.',
    'budget_over': '현재 예상 경비 {total:,.0f}원은 입력하신 예산 {budget:,.0f}원보다 높습니다. 확인된 코스는 유지했습니다.',
    'history_unavailable': '최근 이력 조회 없이 확인된 코스를 구성하고 있습니다.',
    'repeated_supplemental': '확보한 장소를 유지해서 코스를 완성하고 있습니다.',
    'fewer_visits': '일부 날짜는 조회된 장소만 포함해 방문 수를 줄였습니다.',
    'failure': '여행 코스를 완성하지 못했습니다. 잠시 후 다시 시도해 주세요.',
}

QUOTE_NAMES = {
    'transport': '왕복 이동',
    'flight': '항공',
    'lodging': '숙박',
}


def progress_message(language: str, key: str, **values: Any) -> str:
    """Return Korean SSE text for a course generation stage key.

    Args:
        language: Legacy locale argument; output is always Korean.
        key: Stage key shared by course nodes and the SSE service.
        values: Travel estimate notices use items, budget_over uses total/budget.
    Returns:
        Progress text only; the existing GENERATING_ROUTE contract is unchanged.
    """
    if key not in PROGRESS_MESSAGES:
        return key
    values = dict(values)
    if key in {"quote_estimated", "quote_missing"}:
        items = values.get("items", ("transport", "lodging"))
        if isinstance(items, str):
            items = re.split(r"[,·/\s]+", items)
        aliases = {
            "항공": "flight",
            "항공권": "flight",
            "숙소": "lodging",
            "숙박": "lodging",
            "교통": "transport",
        }
        names = (
            [aliases.get(item, item) for item in items]
            if isinstance(items, (tuple, list))
            else []
        )
        recognized = [name for name in names if name in QUOTE_NAMES]
        values["items"] = " / ".join(
            QUOTE_NAMES[name]
            for name in (recognized or ["transport", "lodging"])
        )
    if key == "budget_over":
        values.setdefault("total", 0)
        values.setdefault("budget", 0)
    return PROGRESS_MESSAGES[key].format_map(
        defaultdict(str, values)
    )
