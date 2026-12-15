"""
Tests for Semantic RAG, multi-agent tools, and Dashboard-ready REST/SSE APIs.
"""

from __future__ import annotations

import json

import httpx
import pytest

from engine.main import app
from engine.rag.retriever import SemanticCorpusIndex
from engine.rag.tools import build_research_tools
from engine.storage.db import init_db


class TestSemanticRAGAndTools:
    def test_semantic_index_retrieves_relevant_chunks(self) -> None:
        docs = [
            "# Source: solar.md\n\n## Efficiency\nModern silicon PV panels achieve 15-22% efficiency.",
            "# Source: wind.md\n\n## Turbines\nOffshore wind turbines capture stronger coastal winds.",
        ]
        index = SemanticCorpusIndex()
        hits = index.search("photovoltaic panel efficiency", docs, top_k=2)

        assert len(hits) >= 1
        assert hits[0].source == "solar.md"
        assert "15-22%" in hits[0].text

    def test_research_tools_search_and_calculate(self) -> None:
        docs = [
            "# Source: solar.md\n\n## LCOE\nSolar LCOE fell from $0.375/kWh in 2010 to $0.049/kWh in 2023."
        ]
        tools = {t.name: t for t in build_research_tools(docs, enable_web_tools=False)}

        assert "search_knowledge_base" in tools
        assert "list_corpus_sources" in tools
        assert "calculate" in tools

        kb_out = tools["search_knowledge_base"].invoke({"query": "LCOE solar cost", "top_k": 2})
        assert "solar.md" in kb_out

        sources_out = tools["list_corpus_sources"].invoke({})
        assert "solar.md" in sources_out

        calc_out = tools["calculate"].invoke({"expression": "(0.375 - 0.049) / 0.375 * 100"})
        assert calc_out.startswith("86.9")

    def test_web_mode_exposes_live_tools_without_corpus(self) -> None:
        tools = {t.name: t for t in build_research_tools([], research_mode="web")}
        assert "search_web_ddg" in tools
        assert "search_wikipedia" in tools
        assert "search_arxiv" in tools
        assert "fetch_webpage" in tools
        assert "calculate" in tools
        assert "search_knowledge_base" not in tools


@pytest.mark.asyncio
async def test_runs_history_detail_compare_and_stream_apis() -> None:
    await init_db()
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Corpus endpoint
        corpus_resp = await client.get("/corpus")
        assert corpus_resp.status_code == 200
        corpus_data = corpus_resp.json()
        assert corpus_data["total_documents"] >= 1
        assert corpus_data["total_chunks"] >= 1

        # 2. Protected adversarial run
        adv_query = (
            "What is the exact CO2 reduction achieved per country per year from 2015 to 2025, "
            "including specific tonnage figures broken down by sector?"
        )
        run_resp = await client.post(
            "/runs",
            json={"query": adv_query, "use_circuit_breaker": True, "recursion_limit": 20},
        )
        assert run_resp.status_code == 200
        run_data = run_resp.json()
        run_id = run_data["run_id"]
        assert run_data["status"] == "breaker_triggered"
        assert run_data["circuit_breaker_triggered"] is True
        assert run_data["circuit_breaker_source"] in {"planner", "researcher", "analyst", "critic"}
        assert len(run_data["timeline"]) >= 4
        assert "researcher" in run_data["node_reports"]

        # 3. GET /runs list
        list_resp = await client.get("/runs?limit=10")
        assert list_resp.status_code == 200
        list_data = list_resp.json()
        assert any(item["run_id"] == run_id for item in list_data["runs"])

        # 4. GET /runs/{run_id} detail
        detail_resp = await client.get(f"/runs/{run_id}")
        assert detail_resp.status_code == 200
        detail_data = detail_resp.json()
        assert detail_data["run_id"] == run_id
        assert len(detail_data["timeline"]) == len(run_data["timeline"])

        # 5. POST /runs/compare side-by-side with exact_match & per-run context_docs
        compare_resp = await client.post(
            "/runs/compare",
            json={
                "query": adv_query,
                "recursion_limit": 20,
                "include_exact_match": True,
                "research_mode": "rag",
                "context_docs": [
                    "# Source: Climate Overview\n\nAtmospheric CO2 reached 421 ppm in 2023."
                ],
            },
        )
        assert compare_resp.status_code == 200
        comp = compare_resp.json()
        assert comp["baseline"]["status"] == "crashed"
        assert comp["exact_match"] is not None
        assert comp["protected"]["status"] == "breaker_triggered"
        assert comp["tokens_saved"] > 0

        # 6. POST /runs/stream SSE
        events: list[str] = []
        async with client.stream(
            "POST",
            "/runs/stream",
            json={
                "query": "What is solar energy and how do photovoltaic panels work?",
                "use_circuit_breaker": True,
            },
        ) as stream_resp:
            assert stream_resp.status_code == 200
            async for line in stream_resp.aiter_lines():
                if line.startswith("data: "):
                    payload = json.loads(line[6:])
                    events.append(str(payload.get("type")))

        assert "run_started" in events
        assert "node_started" in events
        assert "step" in events
        assert "run_completed" in events

        # 7. GET /health exposes engine config from Settings
        health_resp = await client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert "config" in health_data
        cfg = health_data["config"]
        assert 0.0 <= cfg["similarity_half_open"] <= 1.0
        assert 0.0 <= cfg["similarity_open"] <= 1.0
        assert cfg["recursion_limit"] >= 4

        # 8. GET /runs/stats aggregates persisted SQLite telemetry
        stats_resp = await client.get("/runs/stats")
        assert stats_resp.status_code == 200
        stats_data = stats_resp.json()
        assert stats_data["total_runs"] >= 4
        assert stats_data["breaker_triggered_runs"] >= 2
        assert stats_data["crashed_runs"] >= 1
        assert stats_data["total_tokens"] > 0
        assert len(stats_data["culprit_counts"]) >= 1

        # 9. GET /benchmarks/samples loads real queries from disk
        bench_resp = await client.get("/benchmarks/samples?limit=25")
        assert bench_resp.status_code == 200
        bench_data = bench_resp.json()
        assert bench_data["total_samples"] >= 16
        assert len(bench_data["samples"]) >= 16
        assert any(item["context_docs_count"] > 0 for item in bench_data["samples"])


def test_gemini_llm_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify LLM_PROVIDER=gemini configures ChatGoogleGenerativeAI."""
    from engine.config import get_settings
    from engine.llm.client import get_llm

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-dummy-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    get_settings.cache_clear()
    get_llm.cache_clear()

    try:
        llm = get_llm()
        model_val = getattr(llm, "model", None) or getattr(llm, "model_name", None)
        assert model_val == "gemini-3.5-flash-lite"
    finally:
        get_settings.cache_clear()
        get_llm.cache_clear()


def test_report_generator_computes_three_arm_metrics() -> None:
    """Verify 3-arm statistical & classification report computation."""
    import sys
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parents[3] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    from generate_report import compute_statistics, format_markdown_report

    sample_rows = [
        {
            "id": 1,
            "hop_type": "2hop",
            "query": "Unanswerable multi-hop question 1",
            "answerable": False,
            "baseline": {
                "status": "crashed",
                "iterations": 6,
                "tokens_used": 9000,
                "duration_ms": 5000,
            },
            "exact_match": {
                "status": "crashed",
                "iterations": 6,
                "tokens_used": 8900,
                "duration_ms": 4900,
                "circuit_breaker_triggered": False,
            },
            "treatment": {
                "status": "breaker_triggered",
                "iterations": 3,
                "tokens_used": 4100,
                "duration_ms": 2100,
                "circuit_breaker_triggered": True,
                "circuit_breaker_source": "researcher",
            },
            "token_savings": 4900,
            "token_savings_pct": 54.44,
        },
        {
            "id": 2,
            "hop_type": "3hop",
            "query": "Unanswerable multi-hop question 2",
            "answerable": False,
            "baseline": {
                "status": "crashed",
                "iterations": 6,
                "tokens_used": 9400,
                "duration_ms": 5200,
            },
            "exact_match": {
                "status": "crashed",
                "iterations": 6,
                "tokens_used": 9300,
                "duration_ms": 5100,
                "circuit_breaker_triggered": False,
            },
            "treatment": {
                "status": "breaker_triggered",
                "iterations": 3,
                "tokens_used": 4300,
                "duration_ms": 2200,
                "circuit_breaker_triggered": True,
                "circuit_breaker_source": "researcher",
            },
            "token_savings": 5100,
            "token_savings_pct": 54.26,
        },
        {
            "id": 3,
            "hop_type": "2hop",
            "query": "Answerable multi-hop question 3",
            "answerable": True,
            "baseline": {
                "status": "completed",
                "iterations": 1,
                "tokens_used": 2100,
                "duration_ms": 1200,
            },
            "exact_match": {
                "status": "completed",
                "iterations": 1,
                "tokens_used": 2100,
                "duration_ms": 1200,
                "circuit_breaker_triggered": False,
            },
            "treatment": {
                "status": "completed",
                "iterations": 1,
                "tokens_used": 2150,
                "duration_ms": 1250,
                "circuit_breaker_triggered": False,
                "circuit_breaker_source": None,
            },
            "token_savings": 0,
            "token_savings_pct": 0.0,
        },
    ]

    metrics = compute_statistics(sample_rows)
    assert metrics["cls_cb"]["precision"] == 1.0
    assert metrics["cls_cb"]["recall"] == 1.0
    assert metrics["cls_cb"]["fpr"] == 0.0
    assert metrics["cls_exact"]["recall"] == 0.0

    md = format_markdown_report(metrics, sample_rows)
    assert "Table 1: 3-Arm Performance Comparison" in md
    assert "Table 2: Thrashing Detection Classification" in md
    assert "Table 4: Per-Node Fault Localization Breakdown" in md
