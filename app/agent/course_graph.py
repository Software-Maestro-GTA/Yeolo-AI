"""Connect ID-only course generation and stream progress and completion."""

import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import aclosing

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agent.course_nodes import CourseGraphNodes
from app.agent.course_state import CourseState
from app.agent.tools.verified_maps import (
    VerifiedMapsProvider,
)
from app.core.config import settings
from app.schemas.course import (
    CourseRequestSchema,
)
from app.services.course_history import CourseHistory
from app.services.maps_cost import MapsCostMetrics

logger = logging.getLogger(__name__)


def build_course_graph(
    provider: VerifiedMapsProvider,
    history: CourseHistory,
) -> CompiledStateGraph:
    """Compile a bounded proposal and ID-resolution loop followed by assembly.

    Args:
        provider: Injectable Text Search provider.
        history: Injectable recent course history storage.

    Returns:
        Compiled graph that retains matched slots and requests only missing ones.

    Raises:
        CourseGenerationError: Some days still lack a usable itinerary after recovery.
    """
    nodes = CourseGraphNodes(provider, history)
    graph = StateGraph(CourseState)

    graph.add_node("prepare", nodes.prepare)
    graph.add_node("draft", nodes.draft)
    graph.add_node("resolve_anchors", nodes.resolve_anchors)
    graph.add_node("verify_places", nodes.verify_places)
    graph.add_node("finalize", nodes.finalize)
    graph.add_node("generate_place_copy", nodes.generate_place_copy)
    graph.add_node("finalize_course", nodes.finalize_course)
    graph.add_node("plan_areas", nodes.plan_areas)
    graph.add_edge(START, "prepare")
    graph.add_edge("prepare", "plan_areas")
    graph.add_edge("plan_areas", "draft")
    graph.add_edge("draft", "verify_places")
    graph.add_conditional_edges("verify_places", nodes.after_places)
    graph.add_edge("resolve_anchors", "finalize")
    graph.add_edge("finalize", "generate_place_copy")
    graph.add_edge("generate_place_copy", "finalize_course")
    graph.add_edge("finalize_course", END)

    return graph.compile().with_config({"recursion_limit": 100})


async def stream_course_generation(
    request: CourseRequestSchema, *, deadline: float | None = None
) -> AsyncGenerator[tuple[str, dict]]:
    """Stream existing progress/complete payloads while the graph actually executes.

    A request-wide timeout and generator closure cancel active graph work.
    Completion is published only after the graph and provider close successfully.
    """
    completed: dict | None = None
    provider = VerifiedMapsProvider(
        concurrency=settings.COURSE_MAPS_CONCURRENCY, language=request.language
    )
    now = asyncio.get_running_loop().time()
    request_deadline = min(
        deadline if deadline is not None else float("inf"),
        now + settings.COURSE_TIMEOUT_SECONDS,
    )
    remaining = max(0.0, request_deadline - now)
    # Leave up to one second for cancelled provider/graph work to close cleanly.
    processing_deadline = request_deadline - min(1.0, remaining * 0.1)
    try:
        async with asyncio.timeout_at(processing_deadline) as timeout:
            async with provider:
                graph = build_course_graph(provider, CourseHistory())
                async with aclosing(
                    graph.astream(
                        {"request": request, "attempt": 0, "deadline": timeout.when()},
                        stream_mode=["custom", "updates"],
                    )
                ) as events:
                    async for mode, value in events:
                        if mode == "custom":
                            yield "progress", value
                        elif "finalize_course" in value and value[
                            "finalize_course"
                        ].get("course"):
                            completed = {
                                "course": value["finalize_course"][
                                    "course"
                                ].model_dump(by_alias=True, context={"public_response": True})
                            }
    finally:
        metrics = getattr(provider, "metrics", None)
        if isinstance(metrics, MapsCostMetrics):
            try:
                snapshot = metrics.snapshot()
                counts = snapshot["skus"].values()
                logger.info("Maps request cost summary: %s", snapshot, extra={
                    "event": "course_maps_summary",
                    "maps_requests": sum(item["requests"] for item in counts),
                    "maps_errors": sum(item["errors"] for item in counts),
                })
            except Exception:  # noqa: BLE001 - diagnostic counters cannot discard a completed course
                logger.warning("Maps request cost summary unavailable")
    if completed is not None:
        yield "complete", completed
