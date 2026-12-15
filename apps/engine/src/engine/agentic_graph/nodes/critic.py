"""
Critic agent node.

Evaluates whether the combined Researcher notes and Analyst verification are
sufficient to answer the query accurately, returning SATISFIED or RETRY.
"""

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage

from engine.agentic_graph.state import AgentState
from engine.llm.client import extract_message_text, get_llm

logger = logging.getLogger(__name__)

FORCE_SATISFIED_MARKER = "FORCE_SATISFIED"


def critic_node(state: AgentState) -> dict:
    """LangGraph node: Critic."""
    query = state["query"]
    research_notes = state.get("research_notes", "")
    analysis = state.get("analysis", "")
    iteration = state.get("iteration_count", 0)

    logger.info(f"[Critic] Iteration {iteration} | Evaluating evidence and analysis...")

    system_prompt = (
        "You are a Critic agent in a multi-agent RAG pipeline. Act as a strict gatekeeper: "
        "your job is to evaluate whether the Researcher's findings and Analyst's verification "
        "actually contain the verified answer to EVERY part of the user's query.\n\n"
        "Respond with EXACTLY one of:\n"
        "  RETRY: <specific missing data or research gap>\n"
        "  SATISFIED: <brief confirmation of the verified answer>\n\n"
        "CRITICAL RULE: Never respond SATISFIED if the requested answer or specific metrics "
        "were not retrieved, even if the Researcher states the data was unavailable. "
        "If required facts are missing or Analyst marked VERIFICATION: INCOMPLETE, respond RETRY."
    )

    analysis_block = f"\n\nAnalyst Verification:\n{analysis}" if analysis else ""
    human_prompt = (
        f"Original query: {query}\n\n"
        f"Researcher's findings:\n{research_notes}"
        f"{analysis_block}\n\n"
        "Is this research sufficient to answer the query completely? "
        "If the Analyst marked VERIFICATION: INCOMPLETE or key requested data is missing, "
        "respond with RETRY."
    )

    llm = get_llm()
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]
    response = llm.invoke(messages)
    critique_text = extract_message_text(response)

    verdict = _parse_verdict(critique_text)
    new_iteration = iteration + 1

    logger.info(f"[Critic] Iteration {iteration} → {new_iteration} | Verdict: {verdict}")

    return {
        "critique": critique_text,
        "iteration_count": new_iteration,
        "messages": [response],
    }


def _parse_verdict(critique_text: str) -> str:
    """Extract RETRY or SATISFIED from the critic's response."""
    upper = critique_text.upper()
    if upper.startswith("SATISFIED") or ("\nSATISFIED" in upper and "RETRY" not in upper):
        return "SATISFIED"
    if "SATISFIED" in upper and "RETRY:" not in upper:
        return "SATISFIED"
    return "RETRY"


def should_continue(state: AgentState) -> str:
    """Route after Critic: Writer on breaker trip or SATISFIED, else loop to Planner."""
    if state.get("circuit_breaker_triggered", False):
        logger.info("[Critic] → routing to Writer (Circuit Breaker triggered)")
        return "writer"

    critique = state.get("critique", "RETRY")
    if _parse_verdict(critique) == "SATISFIED":
        logger.info("[Critic] → routing to Writer (SATISFIED)")
        return "writer"

    logger.info("[Critic] → routing to Planner (RETRY)")
    return "planner"
