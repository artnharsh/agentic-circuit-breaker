"""
LangGraph StateGraph definition — the Multi-Agent RAG & Circuit Breaker pipeline.

Graph topology:
    START → planner → researcher → analyst → critic
               ▲                                │
               └──────────── RETRY ─────────────┘
                                                │ SATISFIED
                                                ▼
                                              writer → END

When `interceptor_ctx` is provided with `use_circuit_breaker=True`:
  - `planner`, `researcher`, `analyst`, and `critic` are each wrapped by
    `agentic_circuit_breaker.CircuitBreaker.watch()`, giving every agent node
    its own independent CLOSED → HALF_OPEN → OPEN FSM.
  - The moment ANY node enters OPEN, `circuit_breaker_triggered=True` and
    `circuit_breaker_source=<node_name>` are injected into state, and the
    pipeline immediately routes to `writer` for forced partial summarization.

When `use_circuit_breaker=False` (baseline):
  - `CircuitBreaker` runs in `"observe"` shadow mode (if `interceptor_ctx` is
    passed) so similarity curves and tokens are logged without interrupting,
    reproducing the `GraphRecursionError` failure mode on adversarial queries.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

from langgraph.graph import END, START, StateGraph

from engine.agentic_graph.nodes.analyst import analyst_node
from engine.agentic_graph.nodes.critic import critic_node, should_continue
from engine.agentic_graph.nodes.planner import planner_node
from engine.agentic_graph.nodes.researcher import researcher_node
from engine.agentic_graph.nodes.writer import writer_node
from engine.agentic_graph.state import AgentState
from engine.config import get_settings

if TYPE_CHECKING:
    from engine.interceptor.hooks import InterceptorContext

logger = logging.getLogger(__name__)


def _route_or_break(next_node: str) -> Callable[[AgentState], str]:
    """Return a conditional edge that jumps to `writer` if the breaker tripped."""

    def router(state: AgentState) -> str:
        if state.get("circuit_breaker_triggered", False):
            logger.info(
                f"[Graph] Breaker tripped by '{state.get('circuit_breaker_source')}' → writer"
            )
            return "writer"
        return next_node

    router.__name__ = f"route_to_{next_node}_or_writer"
    return router


def build_graph(
    interceptor_ctx: InterceptorContext | None = None,
    use_circuit_breaker: bool = False,
):
    """
    Build and compile the multi-agent LangGraph StateGraph.

    Args:
        interceptor_ctx: Optional InterceptorContext providing CircuitBreaker hooks.
        use_circuit_breaker: Kept for API compatibility; controls breaker intervention
            when creating InterceptorContext if not already set.
    """
    settings = get_settings()
    mode = (
        (
            "protected"
            if (interceptor_ctx.use_circuit_breaker or use_circuit_breaker)
            else "baseline-observed"
        )
        if interceptor_ctx is not None
        else "baseline"
    )
    logger.info(
        f"Building multi-agent graph | mode={mode} | recursion_limit={settings.recursion_limit}"
    )

    if interceptor_ctx is not None:
        from engine.interceptor.hooks import wrap_node

        _planner = wrap_node(planner_node, "planner", interceptor_ctx)
        _researcher = wrap_node(researcher_node, "researcher", interceptor_ctx)
        _analyst = wrap_node(analyst_node, "analyst", interceptor_ctx)
        _critic = wrap_node(critic_node, "critic", interceptor_ctx)
        _writer = wrap_node(writer_node, "writer", interceptor_ctx)
    else:
        _planner = planner_node
        _researcher = researcher_node
        _analyst = analyst_node
        _critic = critic_node
        _writer = writer_node

    workflow = StateGraph(AgentState)

    workflow.add_node("planner", _planner)
    workflow.add_node("researcher", _researcher)
    workflow.add_node("analyst", _analyst)
    workflow.add_node("critic", _critic)
    workflow.add_node("writer", _writer)

    workflow.add_edge(START, "planner")

    workflow.add_conditional_edges(
        "planner",
        _route_or_break("researcher"),
        {"researcher": "researcher", "writer": "writer"},
    )
    workflow.add_conditional_edges(
        "researcher",
        _route_or_break("analyst"),
        {"analyst": "analyst", "writer": "writer"},
    )
    workflow.add_conditional_edges(
        "analyst",
        _route_or_break("critic"),
        {"critic": "critic", "writer": "writer"},
    )
    workflow.add_conditional_edges(
        "critic",
        should_continue,
        {"planner": "planner", "writer": "writer"},
    )
    workflow.add_edge("writer", END)

    compiled = workflow.compile()
    logger.info(f"Multi-agent graph compiled | nodes: {list(compiled.nodes)}")
    return compiled


def get_baseline_graph():
    """Return a baseline (non-intercepted) compiled graph singleton."""
    global _baseline_graph
    if _baseline_graph is None:
        _baseline_graph = build_graph()
    return _baseline_graph


_baseline_graph = None
