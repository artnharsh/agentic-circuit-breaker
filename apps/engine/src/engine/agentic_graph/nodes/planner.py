"""
Planner agent node.

Decomposes the user's query into focused sub-queries, tracks previously tried
angles, and incorporates Critic feedback across iterations.
"""

from __future__ import annotations

import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage

from engine.agentic_graph.state import AgentState
from engine.llm.client import extract_message_text, get_llm

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are a Planner agent in a multi-agent RAG pipeline. "
    "Your job is to plan how to answer the user's query accurately from the available knowledge base.\n\n"
    "Output a concise plan in this format:\n"
    "PLAN: <1-2 sentence strategy>\n"
    "SUB_QUERY_1: <focused search query>\n"
    "SUB_QUERY_2: <optional second search query>\n\n"
    "If previous Critique feedback says data was missing, propose an alternative search angle "
    "or explicitly note the exact constraint that must be verified."
)


def _extract_sub_queries(plan_text: str, fallback_query: str) -> list[str]:
    """Parse SUB_QUERY lines from the planner's output."""
    queries: list[str] = []
    for line in plan_text.splitlines():
        match = re.match(r"^\s*SUB_QUERY(?:_\d+)?\s*:\s*(.+)$", line, flags=re.IGNORECASE)
        if match:
            candidate = match.group(1).strip()
            if candidate and candidate not in queries:
                queries.append(candidate)
    if not queries:
        queries.append(fallback_query)
    return queries[:3]


def planner_node(state: AgentState) -> dict:
    """LangGraph node: Planner."""
    query = state["query"]
    iteration = state.get("iteration_count", 0)
    critique = state.get("critique", "")
    prev_sub_queries = state.get("sub_queries", [])
    prev_analysis = state.get("analysis", "")

    logger.info(f"[Planner] Iteration {iteration} | Planning for query: {query[:80]}...")

    feedback_block = ""
    if critique and "RETRY" in critique.upper():
        feedback_block = (
            f"\n\nPrevious Critic Feedback (iteration {iteration}):\n{critique}\n"
            f"Previous Sub-Queries Tried: {prev_sub_queries}\n"
            f"Previous Gap Analysis: {prev_analysis or 'N/A'}\n"
            "Adjust the retrieval plan to resolve the remaining gaps."
        )

    human_prompt = f"Query: {query}{feedback_block}"
    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=human_prompt),
    ]

    llm = get_llm()
    response = llm.invoke(messages)
    plan_text = extract_message_text(response)
    sub_queries = _extract_sub_queries(plan_text, query)

    logger.info(f"[Planner] Iteration {iteration} | Generated {len(sub_queries)} sub-queries")

    return {
        "plan": plan_text,
        "sub_queries": sub_queries,
        "messages": [response],
    }
