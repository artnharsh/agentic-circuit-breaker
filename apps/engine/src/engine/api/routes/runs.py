"""
Runs API — /runs

Endpoints:
  - POST /runs          Trigger a multi-agent pipeline run and persist trace
  - POST /runs/compare  Execute baseline vs protected side-by-side
  - POST /runs/stream   Execute a run while streaming real-time SSE telemetry
  - GET  /runs          List historical runs (dashboard history table)
  - GET  /runs/{run_id} Fetch run details, per-node breakdown, and step timeline
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from langgraph.errors import GraphRecursionError
from sqlalchemy.ext.asyncio import AsyncSession

from engine.agentic_graph.graph import build_graph
from engine.agentic_graph.state import AgentState
from engine.api.schemas import (
    CompareRequest,
    CompareResponse,
    CulpritCountItem,
    IterationStepSchema,
    NodeSummarySchema,
    RunListResponse,
    RunRequest,
    RunResponse,
    RunStatsResponse,
    RunStatus,
    RunSummaryItem,
)
from engine.config import get_settings
from engine.interceptor.hooks import InterceptorContext, flush_pending_logs
from engine.interceptor.log_store import LogStore, get_run_stats, get_run_with_logs, list_runs
from engine.rag.retriever import load_corpus_documents, resolve_corpus_dir
from engine.storage.db import get_db, get_session_factory, init_db
from engine.storage.models import IterationLog, Run

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/runs", tags=["Runs"])

_db_initialized = False


async def _ensure_db() -> None:
    """Initialize DB tables on first request (idempotent)."""
    global _db_initialized
    if not _db_initialized:
        await init_db()
        _db_initialized = True


def _active_model_name() -> str:
    settings = get_settings()
    provider = settings.llm_provider.lower()
    if provider == "gemini":
        return settings.gemini_model
    if provider == "groq":
        return settings.groq_model
    if provider == "openai":
        return settings.openai_model
    if provider == "anthropic":
        return settings.anthropic_model
    return "mock"


def _load_corpus_docs() -> list[str]:
    """Load corpus documents formatted with filename headers for citation tracking."""
    settings = get_settings()
    corpus_dir = resolve_corpus_dir(settings.corpus_dir)
    docs = load_corpus_documents(corpus_dir)
    return [f"# Source: {name}\n\n{content}" for name, content in docs]


def _serialize_node_reports(ctx: InterceptorContext) -> dict[str, dict[str, object]]:
    report = ctx.build_report()
    out: dict[str, dict[str, object]] = {}
    for name, nr in report.node_reports.items():
        out[name] = {
            "node_name": nr.node_name,
            "call_count": nr.call_count,
            "final_state": nr.final_state.value,
            "max_similarity": round(nr.max_similarity, 4),
            "is_thrashing": nr.is_thrashing,
            "prompt_tokens": nr.token_usage.prompt_tokens,
            "completion_tokens": nr.token_usage.completion_tokens,
            "total_tokens": nr.token_usage.total_tokens,
        }
    return out


def _logs_to_timeline(logs: list[IterationLog]) -> list[IterationStepSchema]:
    timeline: list[IterationStepSchema] = []
    for log in logs:
        pt = log.prompt_tokens or 0
        ct = log.completion_tokens or 0
        timeline.append(
            IterationStepSchema(
                step=log.iteration,
                call_count=log.call_count,
                node=log.node,
                similarity=round(log.similarity, 4) if log.similarity is not None else None,
                breaker_state=log.breaker_state,
                prompt_tokens=pt,
                completion_tokens=ct,
                total_tokens=pt + ct,
                input_text=log.input_text,
                output_text=log.output_text,
                timestamp=log.timestamp,
            )
        )
    return timeline


def _run_to_response(run: Run, logs: list[IterationLog]) -> RunResponse:
    raw_reports: dict[str, dict[str, object]] = (
        json.loads(run.node_reports_json) if run.node_reports_json else {}
    )
    node_reports: dict[str, NodeSummarySchema] = {}
    for name, payload in raw_reports.items():
        node_reports[name] = NodeSummarySchema(
            node_name=str(payload.get("node_name", name)),
            call_count=int(payload.get("call_count", 0)),  # type: ignore[arg-type]
            final_state=str(payload.get("final_state", "CLOSED")),
            max_similarity=float(payload.get("max_similarity", 0.0)),  # type: ignore[arg-type]
            is_thrashing=bool(payload.get("is_thrashing", False)),
            prompt_tokens=int(payload.get("prompt_tokens", 0)),  # type: ignore[arg-type]
            completion_tokens=int(payload.get("completion_tokens", 0)),  # type: ignore[arg-type]
            total_tokens=int(payload.get("total_tokens", 0)),  # type: ignore[arg-type]
        )
    pt = run.total_prompt_tokens or 0
    ct = run.total_completion_tokens or 0
    total = pt + ct
    return RunResponse(
        run_id=run.id,
        status=RunStatus(run.status),
        query=run.query,
        output=run.final_output,
        error=run.error,
        iterations=run.iterations,
        circuit_breaker_enabled=run.circuit_breaker_enabled,
        circuit_breaker_triggered=run.circuit_breaker_triggered,
        circuit_breaker_source=run.circuit_breaker_source,
        trigger_iteration=run.trigger_iteration,
        tokens_used=total or None,
        prompt_tokens=pt,
        completion_tokens=ct,
        duration_ms=round(run.duration_ms, 2) if run.duration_ms is not None else None,
        llm_provider=run.llm_provider,
        llm_model=run.llm_model,
        created_at=run.created_at,
        node_reports=node_reports,
        timeline=_logs_to_timeline(logs),
    )


async def _execute_pipeline_run(
    request: RunRequest,
    *,
    event_queue: asyncio.Queue[dict[str, object]] | None = None,
    event_loop: asyncio.AbstractEventLoop | None = None,
) -> RunResponse:
    """Execute one graph run, persist telemetry to SQLite, and return RunResponse."""
    await _ensure_db()

    settings = get_settings()
    if (
        request.half_open_threshold is not None
        and request.open_threshold is not None
        and request.half_open_threshold >= request.open_threshold
    ):
        raise HTTPException(
            status_code=422,
            detail="half_open_threshold must be strictly less than open_threshold.",
        )

    run_id = str(uuid.uuid4())
    provider = settings.llm_provider.lower()
    model_name = _active_model_name()
    recursion_limit = request.recursion_limit or settings.recursion_limit

    logger.info(
        f"[Run {run_id[:8]}] Starting | provider={provider} ({model_name}) | "
        f"breaker={request.use_circuit_breaker} | query={request.query[:80]}..."
    )

    if event_queue is not None:
        await event_queue.put(
            {
                "type": "run_started",
                "run_id": run_id,
                "query": request.query,
                "use_circuit_breaker": request.use_circuit_breaker,
                "llm_provider": provider,
                "llm_model": model_name,
                "timestamp": datetime.now(UTC).isoformat(),
            }
        )

    if request.context_docs is not None:
        corpus_docs = request.context_docs
    elif request.research_mode == "web":
        corpus_docs = []
    else:
        corpus_docs = _load_corpus_docs()

    initial_state: AgentState = {
        "query": request.query,
        "corpus_docs": corpus_docs,
        "research_mode": request.research_mode,
        "plan": "",
        "sub_queries": [],
        "research_notes": "",
        "tool_trace": [],
        "analysis": "",
        "critique": "",
        "draft": "",
        "final_output": "",
        "iteration_count": 0,
        "circuit_breaker_triggered": False,
        "circuit_breaker_source": None,
        "messages": [],
    }

    factory = get_session_factory()
    async with factory() as db:
        log_store = LogStore(db=db, run_id=run_id)
        await log_store.create_run(
            query=request.query,
            circuit_breaker_enabled=request.use_circuit_breaker,
            llm_provider=provider,
            llm_model=model_name,
        )
        await db.commit()

    ctx = InterceptorContext(
        run_id=run_id,
        use_circuit_breaker=request.use_circuit_breaker,
        half_open_threshold=request.half_open_threshold,
        open_threshold=request.open_threshold,
        similarity_window=request.similarity_window,
        detection_mode=request.detection_mode,
        enable_half_open=request.enable_half_open,
        event_queue=event_queue,
        event_loop=event_loop,
    )
    graph = build_graph(
        interceptor_ctx=ctx,
        use_circuit_breaker=request.use_circuit_breaker,
    )

    started = time.perf_counter()
    try:
        final_state = await asyncio.to_thread(
            graph.invoke,
            initial_state,
            {"recursion_limit": recursion_limit},
        )
        duration_ms = (time.perf_counter() - started) * 1000.0

        iterations = int(final_state.get("iteration_count", 0))
        output = str(final_state.get("final_output", ""))
        breaker_triggered = bool(final_state.get("circuit_breaker_triggered", False))
        breaker_source = final_state.get("circuit_breaker_source") or ctx.breaker.triggered_by
        report = ctx.build_report()
        node_reports_dict = _serialize_node_reports(ctx)
        status = RunStatus.BREAKER_TRIGGERED if breaker_triggered else RunStatus.COMPLETED

        async with factory() as db:
            log_store = LogStore(db=db, run_id=run_id)
            await flush_pending_logs(ctx, db)
            await log_store.finalize_run(
                status=status.value,
                iterations=iterations,
                circuit_breaker_triggered=breaker_triggered,
                circuit_breaker_source=breaker_source,
                trigger_iteration=report.trigger_iteration,
                duration_ms=duration_ms,
                total_prompt_tokens=ctx.token_accumulator.prompt_tokens,
                total_completion_tokens=ctx.token_accumulator.completion_tokens,
                node_reports=node_reports_dict,
                final_output=output,
            )
            await db.commit()
            run_row, logs = await get_run_with_logs(db, run_id)

        response = (
            _run_to_response(run_row, logs)
            if run_row is not None
            else RunResponse(
                run_id=run_id,
                status=status,
                query=request.query,
                output=output or None,
                iterations=iterations,
                circuit_breaker_enabled=request.use_circuit_breaker,
                circuit_breaker_triggered=breaker_triggered,
                circuit_breaker_source=breaker_source,
                trigger_iteration=report.trigger_iteration,
                tokens_used=ctx.token_accumulator.total_tokens or None,
                prompt_tokens=ctx.token_accumulator.prompt_tokens,
                completion_tokens=ctx.token_accumulator.completion_tokens,
                duration_ms=round(duration_ms, 2),
                llm_provider=provider,
                llm_model=model_name,
            )
        )
        if event_queue is not None:
            await event_queue.put(
                {
                    "type": "run_completed",
                    "run": response.model_dump(mode="json"),
                }
            )
        return response

    except GraphRecursionError:
        duration_ms = (time.perf_counter() - started) * 1000.0
        node_reports_dict = _serialize_node_reports(ctx)
        err_msg = (
            f"GraphRecursionError: The agent pipeline exceeded the maximum "
            f"recursion limit ({recursion_limit} steps) without converging on an answer."
        )
        logger.error(
            f"[Run {run_id[:8]}] CRASHED — {err_msg} | tokens={ctx.token_accumulator.total_tokens}"
        )

        async with factory() as db:
            log_store = LogStore(db=db, run_id=run_id)
            await flush_pending_logs(ctx, db)
            await log_store.finalize_run(
                status=RunStatus.CRASHED.value,
                iterations=recursion_limit,
                circuit_breaker_triggered=False,
                duration_ms=duration_ms,
                total_prompt_tokens=ctx.token_accumulator.prompt_tokens,
                total_completion_tokens=ctx.token_accumulator.completion_tokens,
                node_reports=node_reports_dict,
                error=err_msg,
            )
            await db.commit()
            run_row, logs = await get_run_with_logs(db, run_id)

        response = (
            _run_to_response(run_row, logs)
            if run_row is not None
            else RunResponse(
                run_id=run_id,
                status=RunStatus.CRASHED,
                query=request.query,
                error=err_msg,
                iterations=recursion_limit,
                circuit_breaker_enabled=request.use_circuit_breaker,
                circuit_breaker_triggered=False,
                tokens_used=ctx.token_accumulator.total_tokens or None,
                prompt_tokens=ctx.token_accumulator.prompt_tokens,
                completion_tokens=ctx.token_accumulator.completion_tokens,
                duration_ms=round(duration_ms, 2),
                llm_provider=provider,
                llm_model=model_name,
            )
        )
        if event_queue is not None:
            await event_queue.put(
                {
                    "type": "run_completed",
                    "run": response.model_dump(mode="json"),
                }
            )
        return response

    except Exception as exc:
        duration_ms = (time.perf_counter() - started) * 1000.0
        logger.exception(f"[Run {run_id[:8]}] Unexpected error")
        async with factory() as db:
            log_store = LogStore(db=db, run_id=run_id)
            await flush_pending_logs(ctx, db)
            await log_store.finalize_run(
                status=RunStatus.CRASHED.value,
                iterations=0,
                duration_ms=duration_ms,
                total_prompt_tokens=ctx.token_accumulator.prompt_tokens,
                total_completion_tokens=ctx.token_accumulator.completion_tokens,
                error=str(exc),
            )
            await db.commit()
        if event_queue is not None:
            await event_queue.put(
                {
                    "type": "error",
                    "run_id": run_id,
                    "error": str(exc),
                }
            )
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("", response_model=RunResponse, summary="Trigger a multi-agent pipeline run")
async def create_run(request: RunRequest) -> RunResponse:
    """Run the multi-agent pipeline and persist full trace telemetry."""
    return await _execute_pipeline_run(request)


@router.post(
    "/compare",
    response_model=CompareResponse,
    summary="Run Baseline vs Circuit Breaker side-by-side",
)
async def compare_run(request: CompareRequest) -> CompareResponse:
    """Execute the same query unprotected, optionally exact_match, and protected."""
    base_req = RunRequest(
        query=request.query,
        use_circuit_breaker=False,
        half_open_threshold=request.half_open_threshold,
        open_threshold=request.open_threshold,
        similarity_window=request.similarity_window,
        recursion_limit=request.recursion_limit,
        research_mode=request.research_mode,
        context_docs=request.context_docs,
    )
    prot_req = RunRequest(
        query=request.query,
        use_circuit_breaker=True,
        half_open_threshold=request.half_open_threshold,
        open_threshold=request.open_threshold,
        similarity_window=request.similarity_window,
        recursion_limit=request.recursion_limit,
        detection_mode="semantic",
        research_mode=request.research_mode,
        context_docs=request.context_docs,
    )

    baseline = await _execute_pipeline_run(base_req)
    exact_match: RunResponse | None = None
    if request.include_exact_match:
        exact_req = RunRequest(
            query=request.query,
            use_circuit_breaker=True,
            half_open_threshold=request.half_open_threshold,
            open_threshold=request.open_threshold,
            similarity_window=request.similarity_window,
            recursion_limit=request.recursion_limit,
            detection_mode="exact_match",
            research_mode=request.research_mode,
            context_docs=request.context_docs,
        )
        exact_match = await _execute_pipeline_run(exact_req)
    protected = await _execute_pipeline_run(prot_req)

    b_tok = baseline.tokens_used or 0
    p_tok = protected.tokens_used or 0
    saved = max(0, b_tok - p_tok)
    saved_pct = round((saved / b_tok * 100.0), 2) if b_tok > 0 else 0.0
    time_saved = round((baseline.duration_ms or 0.0) - (protected.duration_ms or 0.0), 2)

    return CompareResponse(
        query=request.query,
        baseline=baseline,
        exact_match=exact_match,
        protected=protected,
        tokens_saved=saved,
        tokens_saved_pct=saved_pct,
        time_saved_ms=time_saved,
    )


@router.post("/stream", summary="Stream real-time node & breaker events via SSE")
async def stream_run(request: RunRequest) -> StreamingResponse:
    """Execute a pipeline run while streaming Server-Sent Events (SSE) per step."""
    queue: asyncio.Queue[dict[str, object]] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    async def event_generator() -> AsyncGenerator[str, None]:
        task = asyncio.create_task(
            _execute_pipeline_run(request, event_queue=queue, event_loop=loop)
        )
        try:
            while True:
                if task.done() and queue.empty():
                    break
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=0.5)
                    event_name = str(event.get("type", "message"))
                    yield f"event: {event_name}\ndata: {json.dumps(event)}\n\n"
                    if event_name in ("run_completed", "error"):
                        break
                except TimeoutError:
                    yield ": keep-alive\n\n"
            if not task.done():
                await task
        except asyncio.CancelledError:
            task.cancel()
            raise

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("", response_model=RunListResponse, summary="List historical runs")
async def get_runs(
    db: Annotated[AsyncSession, Depends(get_db)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    status: Annotated[RunStatus | None, Query()] = None,
) -> RunListResponse:
    """Return paginated run history ordered newest first."""
    await _ensure_db()
    rows = await list_runs(
        db,
        limit=limit,
        offset=offset,
        status=status.value if status else None,
    )
    items = [
        RunSummaryItem(
            run_id=r.id,
            query=r.query,
            status=RunStatus(r.status),
            iterations=r.iterations,
            circuit_breaker_enabled=r.circuit_breaker_enabled,
            circuit_breaker_triggered=r.circuit_breaker_triggered,
            circuit_breaker_source=r.circuit_breaker_source,
            tokens_used=(r.total_prompt_tokens or 0) + (r.total_completion_tokens or 0),
            duration_ms=round(r.duration_ms, 2) if r.duration_ms is not None else None,
            llm_provider=r.llm_provider,
            llm_model=r.llm_model,
            created_at=r.created_at,
        )
        for r in rows
    ]
    return RunListResponse(runs=items, count=len(items))


@router.get("/stats", response_model=RunStatsResponse, summary="Aggregate SQLite run statistics")
async def get_runs_stats(
    db: Annotated[AsyncSession, Depends(get_db)],
) -> RunStatsResponse:
    """Return real aggregate telemetry and culprit distribution across all SQLite runs."""
    await _ensure_db()
    stats = await get_run_stats(db)
    return RunStatsResponse(
        total_runs=stats.total_runs,
        completed_runs=stats.completed_runs,
        breaker_triggered_runs=stats.breaker_triggered_runs,
        crashed_runs=stats.crashed_runs,
        running_runs=stats.running_runs,
        failed_runs=stats.failed_runs,
        total_prompt_tokens=stats.total_prompt_tokens,
        total_completion_tokens=stats.total_completion_tokens,
        total_tokens=stats.total_tokens,
        avg_duration_ms=stats.avg_duration_ms,
        avg_crashed_tokens=stats.avg_crashed_tokens,
        avg_triggered_tokens=stats.avg_triggered_tokens,
        culprit_counts=[
            CulpritCountItem(node=node, count=count) for node, count in stats.culprit_counts
        ],
    )


@router.get("/{run_id}", response_model=RunResponse, summary="Get run trace and timeline")
async def get_run_detail(
    run_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> RunResponse:
    """Fetch a single run along with its step-by-step similarity and token timeline."""
    await _ensure_db()
    run_row, logs = await get_run_with_logs(db, run_id)
    if run_row is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return _run_to_response(run_row, logs)
