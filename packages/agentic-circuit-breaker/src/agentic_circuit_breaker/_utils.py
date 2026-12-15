"""
Internal utilities for the Agentic Circuit Breaker library.
"""

from __future__ import annotations

import logging

from .types import TokenUsage

logger = logging.getLogger(__name__)

_NODE_FIELD_HINTS: dict[str, tuple[str, ...]] = {
    "planner": ("plan", "sub_queries", "output", "content"),
    "researcher": ("research_notes", "findings", "output", "content"),
    "analyst": ("analysis", "findings", "verification", "output", "content"),
    "critic": ("critique", "feedback", "output", "content"),
    "writer": ("final_output", "draft", "summary", "output", "content"),
}

_COMMON_OUTPUT_FIELDS: tuple[str, ...] = (
    "output",
    "content",
    "text",
    "response",
    "answer",
    "research_notes",
    "analysis",
    "findings",
    "verification",
    "plan",
    "critique",
    "feedback",
    "final_output",
    "draft",
    "summary",
    "result",
    "reasoning",
)


def _coerce_text(value: object) -> str:
    """Convert string or structured content-block lists into compact plain text."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, dict):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    txt = item["text"].strip()
                    if txt:
                        parts.append(txt)
            else:
                s = str(item).strip()
                if s:
                    parts.append(s)
        return "\n".join(parts)
    return ""


def default_text_extractor(node_name: str, result: dict, state: dict) -> str:
    """
    Default strategy to extract text from a node's output for embedding.

    Tries multiple approaches in priority order:
      1. Node-specific output fields (e.g. planner->plan, analyst->analysis)
      2. Common named output fields (output, content, text, research_notes, etc.)
      3. Last LangChain AIMessage content
      4. Concatenation of all string values in the result dict
    """
    hint_fields = _NODE_FIELD_HINTS.get(node_name.lower(), ())
    for field_name in (*hint_fields, *_COMMON_OUTPUT_FIELDS):
        if field_name in result:
            text = _coerce_text(result.get(field_name))
            if text:
                return text

    messages = result.get("messages", [])
    if messages:
        msg_list = messages if isinstance(messages, list) else [messages]
        for msg in reversed(msg_list):
            if getattr(msg, "type", "") == "ai" or hasattr(msg, "usage_metadata"):
                coerced = _coerce_text(getattr(msg, "content", None))
                if coerced:
                    return coerced
        last_msg = msg_list[-1]
        coerced = _coerce_text(getattr(last_msg, "content", None))
        if coerced:
            return coerced

    parts: list[str] = []
    for key, value in result.items():
        if key == "messages":
            continue
        coerced = _coerce_text(value)
        if coerced:
            parts.append(coerced)

    return " ".join(parts) if parts else ""


def default_input_extractor(node_name: str, state: dict) -> str:
    """Best-effort extraction of input context for observability logs."""
    name = node_name.lower()
    if name == "planner":
        return str(state.get("critique") or state.get("query") or "")[:500]
    if name == "researcher":
        sub_queries = state.get("sub_queries")
        if isinstance(sub_queries, list) and sub_queries:
            return " | ".join(str(q) for q in sub_queries)[:500]
        return str(state.get("plan") or state.get("query") or "")[:500]
    if name == "analyst":
        return str(state.get("research_notes") or state.get("query") or "")[:500]
    if name in ("critic", "writer"):
        return str(
            state.get("analysis") or state.get("research_notes") or state.get("query") or ""
        )[:500]
    return str(state.get("query") or "")[:500]


def _extract_usage_from_message(msg: object) -> TokenUsage:
    """Extract TokenUsage from a single LangChain message object."""
    usage_meta = getattr(msg, "usage_metadata", None)
    if usage_meta and isinstance(usage_meta, dict):
        prompt = int(usage_meta.get("input_tokens", 0))
        completion = int(usage_meta.get("output_tokens", 0))
        total = int(usage_meta.get("total_tokens", 0))
        if total > prompt + completion:
            completion = total - prompt
        return TokenUsage(prompt_tokens=prompt, completion_tokens=completion)

    response_meta = getattr(msg, "response_metadata", None)
    if response_meta and isinstance(response_meta, dict):
        token_usage = response_meta.get("token_usage", {})
        if token_usage and isinstance(token_usage, dict):
            return TokenUsage(
                prompt_tokens=int(token_usage.get("prompt_tokens", 0)),
                completion_tokens=int(token_usage.get("completion_tokens", 0)),
            )
        usage = response_meta.get("usage", {})
        if usage and isinstance(usage, dict):
            return TokenUsage(
                prompt_tokens=int(usage.get("input_tokens", usage.get("prompt_tokens", 0))),
                completion_tokens=int(
                    usage.get("output_tokens", usage.get("completion_tokens", 0))
                ),
            )

    return TokenUsage()


def extract_token_usage_from_result(result: dict) -> TokenUsage:
    """
    Extract and sum token usage across all AI messages returned by a node.

    Supports both single-turn nodes and multi-step tool-calling nodes where a
    node returns multiple AIMessage instances in `result["messages"]`.
    """
    messages = result.get("messages", [])
    if not messages:
        return TokenUsage()

    msg_list = messages if isinstance(messages, list) else [messages]
    total = TokenUsage()
    for msg in msg_list:
        msg_type = getattr(msg, "type", None)
        if msg_type in ("human", "system", "tool"):
            continue
        total = total + _extract_usage_from_message(msg)
    return total
