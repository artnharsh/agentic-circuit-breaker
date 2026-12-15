"""
Analyst agent node.

Verifies the Researcher's retrieved evidence against every constraint of the
original query and explicitly separates verified facts from missing gaps.
"""

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage

from engine.agentic_graph.state import AgentState
from engine.llm.client import extract_message_text, get_llm

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are an Analyst agent in a multi-agent RAG pipeline. "
    "Your job is to audit the Researcher's evidence against every specific constraint "
    "in the user's query (entities, years, granularity, metrics, units).\n\n"
    "Provide a structured verification report:\n"
    "VERIFICATION: SUFFICIENT or INCOMPLETE\n"
    "VERIFIED_FACTS:\n- <fact with source citation if present>\n"
    "MISSING_GAPS:\n- <exact missing requirement, or 'None'>\n\n"
    "Be strict: if the query asks for per-country, per-year, proprietary, or statistical "
    "figures that are absent from the research notes, mark VERIFICATION: INCOMPLETE."
)


def analyst_node(state: AgentState) -> dict:
    """LangGraph node: Analyst."""
    query = state["query"]
    research_notes = state.get("research_notes", "")
    tool_trace = state.get("tool_trace", [])
    iteration = state.get("iteration_count", 0)

    logger.info(f"[Analyst] Iteration {iteration} | Auditing evidence...")

    trace_summary = "\n".join(tool_trace[-5:]) if tool_trace else "None"
    human_prompt = (
        f"Query: {query}\n\n"
        f"Recent Tool Calls:\n{trace_summary}\n\n"
        f"Researcher Notes:\n{research_notes}\n\n"
        "Verify completeness and list any missing requirements."
    )

    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=human_prompt),
    ]

    llm = get_llm()
    response = llm.invoke(messages)
    analysis = extract_message_text(response)

    logger.info(f"[Analyst] Iteration {iteration} | Analysis length: {len(analysis)} chars")

    return {
        "analysis": analysis,
        "messages": [response],
    }
