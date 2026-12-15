"""
Agent tools exposed to the multi-agent pipeline.

Supports two complementary tool profiles:
  1. Grounded RAG tools: semantic vector search over run-scoped context docs
     (e.g. MuSiQue passages or user-uploaded documents), source listing, and math.
  2. Live Open-World tools: DuckDuckGo web search, Wikipedia search, arXiv
     research paper search, and webpage text extraction — requiring zero static corpus.
"""

from __future__ import annotations

import ast
import html
import json
import logging
import operator
import re
import urllib.parse
import xml.etree.ElementTree as ET
from collections.abc import Callable

import httpx
from langchain_core.tools import BaseTool, tool

from engine.rag.retriever import get_corpus_index

logger = logging.getLogger(__name__)

_USER_AGENT = "AgenticCircuitBreaker/0.2 (multi-agent-research; +https://github.com)"

_SAFE_OPS: dict[type[ast.AST], Callable[..., float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}


def _eval_math_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        val = _eval_math_node(node.operand)
        return val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        left = _eval_math_node(node.left)
        right = _eval_math_node(node.right)
        return float(_SAFE_OPS[type(node.op)](left, right))
    raise ValueError("Unsupported mathematical expression.")


def _strip_html(raw_html: str) -> str:
    cleaned = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", raw_html)
    cleaned = re.sub(r"(?s)<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def build_research_tools(
    corpus_docs: list[tuple[str, str]] | list[str],
    *,
    enable_web_tools: bool = False,
    research_mode: str = "auto",
) -> list[BaseTool]:
    """
    Create the toolset bound to the Researcher agent for a run.

    Args:
        corpus_docs: Context documents for this run (benchmark passages or uploaded corpus).
        enable_web_tools: Whether external web/Wikipedia/arXiv tools are enabled in auto mode.
        research_mode: 'rag' (corpus-only), 'web' (live web/academic only), or 'auto'.
    """
    index = get_corpus_index()
    tools: list[BaseTool] = []

    use_rag_tools = research_mode != "web" and bool(corpus_docs)
    use_web_tools = research_mode == "web" or (
        research_mode == "auto" and (enable_web_tools or not corpus_docs)
    )

    if use_rag_tools:

        @tool
        def search_knowledge_base(query: str, top_k: int = 4) -> str:
            """Search the available context documents using semantic vector similarity.

            Use specific keywords or entity questions. Returns matching passages with chunk IDs.
            """
            results = index.search(query, corpus_docs, top_k=max(1, min(top_k, 8)))
            if not results:
                return "NO_RESULTS: No context chunks scored above the minimum relevance threshold."
            lines = [
                f"[{r.chunk_id} | section={r.section} | score={r.score:.3f}]\n{r.text}"
                for r in results
            ]
            return "\n\n---\n\n".join(lines)

        @tool
        def list_corpus_sources() -> str:
            """List all document titles and section headings in the active context."""
            sources = index.list_sources(corpus_docs)
            if not sources:
                return "No context documents loaded."
            payload = [
                {"source": s.source, "chunk_count": s.chunk_count, "sections": s.sections}
                for s in sources
            ]
            return json.dumps(payload, indent=2)

        tools.extend([search_knowledge_base, list_corpus_sources])

    @tool
    def calculate(expression: str) -> str:
        """Safely evaluate arithmetic expressions (e.g. '(1600 - 400) / 1600 * 100')."""
        try:
            tree = ast.parse(expression.strip(), mode="eval")
            value = _eval_math_node(tree)
            return f"{value:.6g}"
        except Exception as exc:  # noqa: BLE001
            return f"Calculation error: {exc}"

    tools.append(calculate)

    if use_web_tools:

        @tool
        def search_web_ddg(query: str, max_results: int = 5) -> str:
            """Search the live web and return titles, URLs, and snippets."""
            try:
                resp = httpx.post(
                    "https://html.duckduckgo.com/html/",
                    data={"q": query},
                    headers={"User-Agent": _USER_AGENT},
                    timeout=10.0,
                    follow_redirects=True,
                )
                if resp.status_code == 200:
                    body = resp.text
                    links = re.findall(
                        r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
                        body,
                        flags=re.DOTALL,
                    )
                    snippets = re.findall(
                        r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>',
                        body,
                        flags=re.DOTALL,
                    )
                    if links:
                        count = max(1, min(max_results, 8))
                        items: list[str] = []
                        for idx, (href, raw_title) in enumerate(links[:count]):
                            title = _strip_html(raw_title)
                            snippet = _strip_html(snippets[idx]) if idx < len(snippets) else ""
                            items.append(f"[{idx + 1}] {title}\nURL: {href}\nSnippet: {snippet}")
                        return "\n\n".join(items)

                # Fallback when DDG HTML returns 202 anti-bot or empty: official DDG Instant Answer + Wikipedia search
                ia_resp = httpx.get(
                    "https://api.duckduckgo.com/",
                    params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
                    headers={"User-Agent": _USER_AGENT},
                    timeout=10.0,
                )
                ia_data = ia_resp.json() if ia_resp.status_code == 200 else {}
                out_parts: list[str] = []
                abstract = str(ia_data.get("AbstractText") or "").strip()
                if abstract:
                    src = str(ia_data.get("AbstractURL") or "https://duckduckgo.com")
                    out_parts.append(f"[ddg:instant] {abstract}\nURL: {src}")
                for topic in (ia_data.get("RelatedTopics") or [])[:3]:
                    if isinstance(topic, dict) and topic.get("Text"):
                        out_parts.append(
                            f"[ddg:related] {topic['Text']}\nURL: {topic.get('FirstURL', '')}"
                        )
                if out_parts:
                    return "\n\n".join(out_parts)

                # Secondary fallback: Wikipedia full-text search
                wiki_resp = httpx.get(
                    "https://en.wikipedia.org/w/api.php",
                    params={
                        "action": "query",
                        "list": "search",
                        "srsearch": query,
                        "format": "json",
                        "srlimit": min(max_results, 5),
                    },
                    headers={"User-Agent": _USER_AGENT},
                    timeout=10.0,
                )
                if wiki_resp.status_code == 200:
                    hits = wiki_resp.json().get("query", {}).get("search", [])
                    if hits:
                        return "\n\n".join(
                            f"[wikipedia:{h['title']}] {_strip_html(str(h.get('snippet', '')))}"
                            for h in hits
                        )
                return f"NO_RESULTS: No live web search hits for '{query}'."
            except Exception as exc:  # noqa: BLE001
                return f"Live web search failed: {exc}"

        @tool
        def search_wikipedia(query: str) -> str:
            """Search Wikipedia and return the summary of the closest matching article."""
            try:
                search_resp = httpx.get(
                    "https://en.wikipedia.org/w/api.php",
                    params={
                        "action": "query",
                        "list": "search",
                        "srsearch": query,
                        "format": "json",
                        "srlimit": 3,
                    },
                    headers={"User-Agent": _USER_AGENT},
                    timeout=10.0,
                )
                search_resp.raise_for_status()
                hits = search_resp.json().get("query", {}).get("search", [])
                if not hits:
                    return f"NO_RESULTS: No Wikipedia article found for '{query}'."

                top_title = str(hits[0]["title"])
                encoded = urllib.parse.quote(top_title.replace(" ", "_"))
                summary_resp = httpx.get(
                    f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded}",
                    headers={"User-Agent": _USER_AGENT},
                    timeout=10.0,
                    follow_redirects=True,
                )
                if summary_resp.status_code == 200:
                    extract = str(summary_resp.json().get("extract", "")).strip()
                    if extract:
                        return f"[wikipedia:{top_title}]\n{extract[:1500]}"
                snippet = _strip_html(str(hits[0].get("snippet", "")))
                return f"[wikipedia:{top_title}]\n{snippet}"
            except Exception as exc:  # noqa: BLE001
                return f"Wikipedia lookup failed: {exc}"

        @tool
        def search_arxiv(query: str, max_results: int = 3) -> str:
            """Search arXiv academic papers and return titles, publication dates, and abstracts."""
            try:
                limit = max(1, min(max_results, 5))
                resp = httpx.get(
                    "https://export.arxiv.org/api/query",
                    params={
                        "search_query": f"all:{query}",
                        "start": 0,
                        "max_results": limit,
                    },
                    headers={"User-Agent": _USER_AGENT},
                    timeout=12.0,
                )
                resp.raise_for_status()
                root = ET.fromstring(resp.text)
                ns = {"atom": "http://www.w3.org/2005/Atom"}
                entries = root.findall("atom:entry", ns)
                if not entries:
                    return f"NO_RESULTS: No arXiv papers found for '{query}'."

                formatted: list[str] = []
                for entry in entries:
                    title = " ".join((entry.findtext("atom:title", "", ns) or "").split())
                    summary = " ".join((entry.findtext("atom:summary", "", ns) or "").split())
                    published = (entry.findtext("atom:published", "", ns) or "")[:10]
                    link = (entry.findtext("atom:id", "", ns) or "").strip()
                    formatted.append(
                        f"[arxiv:{published}] {title}\nURL: {link}\nAbstract: {summary[:600]}"
                    )
                return "\n\n---\n\n".join(formatted)
            except Exception as exc:  # noqa: BLE001
                return f"arXiv lookup failed: {exc}"

        @tool
        def fetch_webpage(url: str) -> str:
            """Fetch and extract readable text from a public HTTP/HTTPS webpage."""
            if not url.startswith(("http://", "https://")):
                return "Invalid URL: must start with http:// or https://"
            try:
                resp = httpx.get(
                    url,
                    headers={"User-Agent": _USER_AGENT},
                    timeout=12.0,
                    follow_redirects=True,
                )
                resp.raise_for_status()
                text = _strip_html(resp.text)
                return text[:2000] if text else "Webpage returned no readable text."
            except Exception as exc:  # noqa: BLE001
                return f"Failed to fetch URL '{url}': {exc}"

        tools.extend([search_web_ddg, search_wikipedia, search_arxiv, fetch_webpage])

    return tools
