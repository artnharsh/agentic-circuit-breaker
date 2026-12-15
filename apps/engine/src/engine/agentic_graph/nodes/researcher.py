"""
Researcher agent node.

Uses semantic vector RAG retrieval plus bound LangChain tools
(`search_knowledge_base`, `list_corpus_sources`, `calculate`, and optional
`search_wikipedia`) to gather grounded evidence for the Planner's sub-queries.
"""

from __future__ import annotations

import logging

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from engine.agentic_graph.state import AgentState
from engine.config import get_settings
from engine.llm.client import extract_message_text, get_llm
from engine.rag.retriever import get_corpus_index
from engine.rag.tools import build_research_tools

logger = logging.getLogger(__name__)

_MAX_TOOL_ROUNDS = 3

_SYSTEM_PROMPT = (
    "You are a Researcher agent in a multi-agent pipeline. "
    "Use your available tools (`search_knowledge_base`, `list_corpus_sources`, `calculate`, "
    "or live tools `search_web_ddg`, `search_wikipedia`, `search_arxiv`, `fetch_webpage`) "
    "to gather grounded facts strictly from retrieved evidence.\n"
    "Only report facts present in the retrieved documents or tool results. "
    "Never guess or extrapolate from pretraining memory. "
    "If required bridge facts, dates, or quantitative figures are absent, state explicitly "
    "what was found and what specific evidence is missing.\n\n"
    "Cite sources in square brackets like [passage_1#c1] or [wikipedia:Title]."
)


def _format_initial_retrieval(query: str, sub_queries: list[str], corpus_docs: list[str]) -> str:
    """Run semantic RAG pre-retrieval for the query and planner sub-queries."""
    index = get_corpus_index()
    seen_chunks: set[str] = set()
    blocks: list[str] = []

    search_queries = list(dict.fromkeys([*sub_queries, query]))[:3]
    for sq in search_queries:
        hits = index.search(sq, corpus_docs, top_k=3, min_score=0.18)
        for hit in hits:
            if hit.chunk_id in seen_chunks:
                continue
            seen_chunks.add(hit.chunk_id)
            blocks.append(
                f"[{hit.chunk_id} | section={hit.section} | score={hit.score:.3f}]\n{hit.text}"
            )

    if not blocks:
        return "No directly relevant documents found in the corpus."
    return "\n\n---\n\n".join(blocks[:5])


def researcher_node(state: AgentState) -> dict:
    """LangGraph node: Researcher (with semantic RAG + tool calling)."""
    query = state["query"]
    corpus_docs = state.get("corpus_docs", [])
    iteration = state.get("iteration_count", 0)
    plan = state.get("plan", "")
    sub_queries = state.get("sub_queries") or [query]
    previous_critique = state.get("critique", "")
    existing_trace = list(state.get("tool_trace") or [])

    logger.info(f"[Researcher] Iteration {iteration} | Query: {query[:80]}...")

    settings = get_settings()
    research_mode = state.get("research_mode", "auto")
    tools = build_research_tools(
        corpus_docs,
        enable_web_tools=settings.enable_web_tools,
        research_mode=research_mode,
    )
    tool_map = {t.name: t for t in tools}

    if research_mode == "web" or not corpus_docs:
        initial_context = (
            "Live web/academic mode active — no local documents provided. "
            "Use your web, Wikipedia, and arXiv tools to investigate the query."
        )
    else:
        initial_context = _format_initial_retrieval(query, sub_queries, corpus_docs)

    critique_context = ""
    if previous_critique and "RETRY" in previous_critique.upper():
        critique_context = (
            f"\n\nPrevious critique feedback (iteration {iteration}):\n"
            f"{previous_critique}\n"
            "Verify with your tools whether any additional corpus document covers this gap."
        )

    plan_block = f"\n\nPlanner Strategy:\n{plan}" if plan else ""
    human_prompt = (
        f"Query: {query}\n"
        f"Sub-Queries: {sub_queries}"
        f"{plan_block}\n\n"
        f"Available corpus documents:\n{initial_context}"
        f"{critique_context}\n\n"
        "Use tools if you need additional searches, source checks, or calculations, "
        "then summarize the verified research findings clearly."
    )

    llm = get_llm()
    llm_with_tools = llm.bind_tools(tools)

    conversation: list[BaseMessage] = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=human_prompt),
    ]
    new_messages: list[BaseMessage] = []
    run_trace: list[str] = []

    response = llm_with_tools.invoke(conversation)
    conversation.append(response)
    new_messages.append(response)

    rounds = 0
    while getattr(response, "tool_calls", None) and rounds < _MAX_TOOL_ROUNDS:
        rounds += 1
        for call in response.tool_calls:
            tool_name = call.get("name", "")
            tool_args = call.get("args", {})
            tool_id = call.get("id", f"call_{rounds}_{tool_name}")

            tool_obj = tool_map.get(tool_name)
            if tool_obj is None:
                tool_output = f"Unknown tool: {tool_name}"
            else:
                try:
                    tool_output = str(tool_obj.invoke(tool_args))
                except Exception as exc:  # noqa: BLE001
                    tool_output = f"Tool '{tool_name}' error: {exc}"

            run_trace.append(
                f"iter={iteration} {tool_name}({tool_args}) -> {len(tool_output)} chars"
            )
            tool_msg = ToolMessage(content=tool_output, tool_call_id=tool_id)
            conversation.append(tool_msg)
            new_messages.append(tool_msg)

        response = llm_with_tools.invoke(conversation)
        conversation.append(response)
        new_messages.append(response)

    # If the model ended on a tool call after exhausting rounds, force a text synthesis
    extracted_text = extract_message_text(response)
    if getattr(response, "tool_calls", None) or not extracted_text:
        conversation.append(
            HumanMessage(
                content="Stop calling tools and synthesize your findings and any missing gaps now."
            )
        )
        final_resp = llm.invoke(conversation)
        new_messages.append(final_resp)
        research_notes = extract_message_text(final_resp)
    else:
        research_notes = extracted_text

    if not research_notes and isinstance(response, AIMessage):
        research_notes = "No research summary could be produced from the corpus."

    logger.info(
        f"[Researcher] Iteration {iteration} | Tool calls: {len(run_trace)} | "
        f"Notes length: {len(research_notes)} chars"
    )

    return {
        "research_notes": research_notes,
        "tool_trace": [*existing_trace, *run_trace],
        "messages": new_messages,
    }
