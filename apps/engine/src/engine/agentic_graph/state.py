"""
Shared agent state schema for the LangGraph multi-agent pipeline.

All nodes read from and write to AgentState. LangGraph passes this TypedDict
through the graph, merging updates from each node.
"""

from __future__ import annotations

from typing import Annotated, NotRequired

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    """Shared state passed across Planner, Researcher, Analyst, Critic, and Writer."""

    # ── Input ─────────────────────────────────────────────────────────────────
    query: str
    """Original user query."""

    corpus_docs: list[str]
    """Pre-loaded context documents (benchmark passages or uploaded corpus)."""

    research_mode: NotRequired[str]
    """Tool/retrieval mode: 'auto', 'rag' (context docs only), or 'web' (live web/arXiv)."""

    # ── Multi-agent intermediate results ──────────────────────────────────────
    plan: NotRequired[str]
    """Execution plan produced by the Planner agent."""

    sub_queries: NotRequired[list[str]]
    """Focused sub-queries produced by the Planner agent."""

    research_notes: str
    """Evidence and citations gathered by the tool-using Researcher agent."""

    tool_trace: NotRequired[list[str]]
    """Log of tool invocations executed by the Researcher."""

    analysis: NotRequired[str]
    """Verification & gap assessment produced by the Analyst agent."""

    critique: str
    """Quality gatekeeper feedback from Critic ('RETRY: ...' or 'SATISFIED: ...')."""

    # ── Output ────────────────────────────────────────────────────────────────
    draft: str
    """Intermediate draft produced by the Writer."""

    final_output: str
    """Final answer (or forced partial synthesis) returned to the caller."""

    # ── Bookkeeping & Circuit Breaker ─────────────────────────────────────────
    iteration_count: int
    """Number of full multi-agent cycles completed."""

    circuit_breaker_triggered: bool
    """True when the CircuitBreaker transitions to OPEN."""

    circuit_breaker_source: NotRequired[str | None]
    """Name of the specific agent node that triggered the breaker."""

    # ── LangGraph messages channel ────────────────────────────────────────────
    messages: Annotated[list[BaseMessage], add_messages]
    """Accumulated conversation messages (via LangGraph add_messages reducer)."""
