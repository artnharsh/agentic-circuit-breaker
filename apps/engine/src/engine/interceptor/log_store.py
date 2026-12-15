"""
Middleware Interceptor — log_store.py

Writes and reads structured run and iteration trace rows in SQLite.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import case, desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from engine.storage.models import IterationLog, Run

logger = logging.getLogger(__name__)


class LogStore:
    """Async log store backed by SQLite via SQLAlchemy."""

    def __init__(self, db: AsyncSession, run_id: str) -> None:
        self._db = db
        self._run_id = run_id
        self._token_totals: dict[str, int] = {"prompt": 0, "completion": 0}

    async def create_run(
        self,
        query: str,
        status: str = "running",
        *,
        circuit_breaker_enabled: bool = False,
        llm_provider: str | None = None,
        llm_model: str | None = None,
    ) -> Run:
        """Insert the initial Run row when a pipeline invocation starts."""
        run = Run(
            id=self._run_id,
            query=query,
            status=status,
            circuit_breaker_enabled=circuit_breaker_enabled,
            llm_provider=llm_provider,
            llm_model=llm_model,
        )
        self._db.add(run)
        await self._db.flush()
        logger.debug(f"[LogStore] Created Run row: {self._run_id}")
        return run

    async def log_iteration(
        self,
        *,
        iteration: int,
        node: str,
        call_count: int | None = None,
        embedding: list[float] | None = None,
        similarity: float | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        breaker_state: str | None = None,
        input_text: str = "",
        output_text: str = "",
    ) -> IterationLog:
        """Insert one IterationLog row."""
        log = IterationLog(
            run_id=self._run_id,
            iteration=iteration,
            call_count=call_count,
            node=node,
            similarity=similarity,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            breaker_state=breaker_state,
            input_text=input_text[:500] if input_text else None,
            output_text=output_text[:500] if output_text else None,
            timestamp=datetime.now(UTC),
        )
        if embedding is not None:
            log.set_embedding(embedding)

        self._db.add(log)
        await self._db.flush()

        self._token_totals["prompt"] += prompt_tokens
        self._token_totals["completion"] += completion_tokens
        return log

    async def finalize_run(
        self,
        *,
        status: str,
        iterations: int,
        circuit_breaker_triggered: bool = False,
        circuit_breaker_source: str | None = None,
        trigger_iteration: int | None = None,
        duration_ms: float | None = None,
        total_prompt_tokens: int | None = None,
        total_completion_tokens: int | None = None,
        node_reports: dict[str, dict[str, object]] | None = None,
        final_output: str | None = None,
        error: str | None = None,
    ) -> None:
        """Update the Run row when the pipeline completes or crashes."""
        result = await self._db.execute(select(Run).where(Run.id == self._run_id))
        run = result.scalar_one_or_none()
        if run is None:
            logger.warning(f"[LogStore] Run {self._run_id} not found for finalize.")
            return

        if total_prompt_tokens is not None:
            self._token_totals["prompt"] = total_prompt_tokens
        if total_completion_tokens is not None:
            self._token_totals["completion"] = total_completion_tokens

        run.status = status
        run.iterations = iterations
        run.circuit_breaker_triggered = circuit_breaker_triggered
        run.circuit_breaker_source = circuit_breaker_source
        run.trigger_iteration = trigger_iteration
        run.duration_ms = duration_ms
        run.total_prompt_tokens = self._token_totals["prompt"]
        run.total_completion_tokens = self._token_totals["completion"]
        run.node_reports_json = json.dumps(node_reports) if node_reports is not None else None
        run.final_output = final_output
        run.error = error

        await self._db.flush()
        logger.info(
            f"[LogStore] Run {self._run_id[:8]} finalized | "
            f"status={status} | iterations={iterations} | "
            f"tokens={self._token_totals['prompt']}+{self._token_totals['completion']}"
        )

    async def get_researcher_embeddings(self, last_n: int = 5) -> list[list[float]]:
        """Fetch recent embeddings for the Researcher node in chronological order."""
        result = await self._db.execute(
            select(IterationLog)
            .where(
                IterationLog.run_id == self._run_id,
                IterationLog.node == "researcher",
                IterationLog.embedding_json.is_not(None),
            )
            .order_by(IterationLog.iteration.desc())
            .limit(last_n)
        )
        logs = result.scalars().all()
        embeddings = []
        for log in reversed(logs):
            vec = log.get_embedding()
            if vec is not None:
                embeddings.append(vec)
        return embeddings

    @property
    def total_tokens(self) -> int:
        return self._token_totals["prompt"] + self._token_totals["completion"]


async def list_runs(
    db: AsyncSession,
    *,
    limit: int = 50,
    offset: int = 0,
    status: str | None = None,
) -> list[Run]:
    """Return recent pipeline runs ordered newest first."""
    stmt = select(Run).order_by(desc(Run.created_at)).offset(offset).limit(limit)
    if status:
        stmt = (
            select(Run)
            .where(Run.status == status)
            .order_by(desc(Run.created_at))
            .offset(offset)
            .limit(limit)
        )
    res = await db.execute(stmt)
    return list(res.scalars().all())


async def get_run_with_logs(
    db: AsyncSession,
    run_id: str,
) -> tuple[Run | None, list[IterationLog]]:
    """Return a Run row alongside its ordered IterationLog timeline."""
    run_res = await db.execute(select(Run).where(Run.id == run_id))
    run = run_res.scalar_one_or_none()
    if run is None:
        return None, []

    logs_res = await db.execute(
        select(IterationLog)
        .where(IterationLog.run_id == run_id)
        .order_by(IterationLog.iteration.asc(), IterationLog.id.asc())
    )
    return run, list(logs_res.scalars().all())


@dataclass(frozen=True)
class RunAggregateStats:
    """Aggregate SQLite statistics across all recorded runs."""

    total_runs: int
    completed_runs: int
    breaker_triggered_runs: int
    crashed_runs: int
    running_runs: int
    failed_runs: int
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    avg_duration_ms: float | None
    avg_crashed_tokens: float | None
    avg_triggered_tokens: float | None
    culprit_counts: list[tuple[str, int]]


async def get_run_stats(db: AsyncSession) -> RunAggregateStats:
    """Compute real aggregate metrics across every persisted Run row in SQLite."""
    agg_stmt = select(
        func.count(Run.id),
        func.coalesce(func.sum(case((Run.status == "completed", 1), else_=0)), 0),
        func.coalesce(func.sum(case((Run.status == "breaker_triggered", 1), else_=0)), 0),
        func.coalesce(func.sum(case((Run.status == "crashed", 1), else_=0)), 0),
        func.coalesce(func.sum(case((Run.status == "running", 1), else_=0)), 0),
        func.coalesce(func.sum(case((Run.status == "failed", 1), else_=0)), 0),
        func.coalesce(func.sum(func.coalesce(Run.total_prompt_tokens, 0)), 0),
        func.coalesce(func.sum(func.coalesce(Run.total_completion_tokens, 0)), 0),
        func.avg(Run.duration_ms),
        func.avg(
            case(
                (
                    Run.status == "crashed",
                    func.coalesce(Run.total_prompt_tokens, 0)
                    + func.coalesce(Run.total_completion_tokens, 0),
                ),
                else_=None,
            )
        ),
        func.avg(
            case(
                (
                    Run.status == "breaker_triggered",
                    func.coalesce(Run.total_prompt_tokens, 0)
                    + func.coalesce(Run.total_completion_tokens, 0),
                ),
                else_=None,
            )
        ),
    )
    row = (await db.execute(agg_stmt)).one()

    culprit_stmt = (
        select(Run.circuit_breaker_source, func.count(Run.id))
        .where(
            Run.circuit_breaker_triggered.is_(True),
            Run.circuit_breaker_source.is_not(None),
        )
        .group_by(Run.circuit_breaker_source)
        .order_by(desc(func.count(Run.id)))
    )
    culprit_rows = (await db.execute(culprit_stmt)).all()

    prompt_total = int(row[6] or 0)
    completion_total = int(row[7] or 0)

    return RunAggregateStats(
        total_runs=int(row[0] or 0),
        completed_runs=int(row[1] or 0),
        breaker_triggered_runs=int(row[2] or 0),
        crashed_runs=int(row[3] or 0),
        running_runs=int(row[4] or 0),
        failed_runs=int(row[5] or 0),
        total_prompt_tokens=prompt_total,
        total_completion_tokens=completion_total,
        total_tokens=prompt_total + completion_total,
        avg_duration_ms=round(float(row[8]), 2) if row[8] is not None else None,
        avg_crashed_tokens=round(float(row[9]), 1) if row[9] is not None else None,
        avg_triggered_tokens=round(float(row[10]), 1) if row[10] is not None else None,
        culprit_counts=[(str(src), int(cnt)) for src, cnt in culprit_rows if src],
    )
