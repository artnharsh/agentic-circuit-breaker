"""
Writer agent node.

Produces a final cited report when Critic approves, or a graceful partial
synthesis when the Circuit Breaker interrupts a semantic thrashing loop.
"""

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage

from engine.agentic_graph.state import AgentState
from engine.llm.client import extract_message_text, get_llm

logger = logging.getLogger(__name__)

_NORMAL_SYSTEM_PROMPT = (
    "You are a Writer agent in a multi-agent RAG pipeline. "
    "Produce a clear, accurate, well-structured final answer grounded in the "
    "verified research and analysis. Preserve source citations like [doc#c1]. "
    "Do not invent facts not present in the evidence."
)

_FORCED_SUMMARY_SYSTEM_PROMPT = (
    "You are a Writer agent in a multi-agent RAG pipeline. "
    "The Agentic Circuit Breaker intervened to halt a semantic thrashing loop "
    "because the knowledge base does not contain the full specific dataset requested.\n"
    "Produce a clear PARTIAL ANSWER that:\n"
    "  1. States transparently that execution was halted by the circuit breaker\n"
    "  2. Summarizes any related verified facts found in the corpus\n"
    "  3. Lists the exact missing information\n"
    "  4. Recommends external authoritative sources where the user can find the missing data\n"
    "Never hallucinate missing numbers."
)


def writer_node(state: AgentState) -> dict:
    """LangGraph node: Writer."""
    query = state["query"]
    research_notes = state.get("research_notes", "")
    analysis = state.get("analysis", "")
    iteration_count = state.get("iteration_count", 0)
    circuit_breaker_triggered = state.get("circuit_breaker_triggered", False)
    breaker_source = state.get("circuit_breaker_source")

    mode = "forced-summarization" if circuit_breaker_triggered else "normal"
    logger.info(
        f"[Writer] Composing {'partial answer' if circuit_breaker_triggered else 'final answer'} "
        f"| mode={mode} | iterations={iteration_count} | source={breaker_source}"
    )

    analysis_block = f"\n\nAnalyst Verification:\n{analysis}" if analysis else ""
    if circuit_breaker_triggered:
        system_prompt = _FORCED_SUMMARY_SYSTEM_PROMPT
        human_prompt = (
            f"Query: {query}\n"
            f"Tripped Agent Node: {breaker_source or 'unknown'}\n\n"
            f"Research notes gathered (partial — corpus could not fully answer):\n"
            f"{research_notes or 'No relevant information was found in the corpus.'}"
            f"{analysis_block}\n\n"
            "Write a structured partial answer acknowledging the circuit breaker intervention."
        )
    else:
        system_prompt = _NORMAL_SYSTEM_PROMPT
        human_prompt = (
            f"Query: {query}\n\n"
            f"Research notes (approved by Critic):\n{research_notes}"
            f"{analysis_block}\n\n"
            "Write a comprehensive, cited final answer."
        )

    llm = get_llm()
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]
    response = llm.invoke(messages)
    final_output = extract_message_text(response)

    logger.info(
        f"[Writer] Answer composed | length={len(final_output)} chars | "
        f"circuit_breaker={'triggered' if circuit_breaker_triggered else 'not triggered'}"
    )

    return {
        "draft": final_output,
        "final_output": final_output,
        "messages": [response],
    }
