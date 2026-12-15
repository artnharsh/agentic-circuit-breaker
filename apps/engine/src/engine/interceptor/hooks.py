"""
Middleware Interceptor — hooks.py

Integrates the standalone `agentic_circuit_breaker.CircuitBreaker` library
into the Engine service, bridging real-time per-node FSM telemetry to:
  1. PendingLog accumulation → async batch flush to SQLite (LogStore / IterationLog)
  2. Optional asyncio.Queue → live Server-Sent Events (SSE) for the React dashboard
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

from agentic_circuit_breaker import (
    BreakerState,
    CircuitBreaker,
    CircuitBreakerStateMachine,
    RunReport,
    StepEvent,
    TokenUsage,
)
from agentic_circuit_breaker._utils import (
    default_input_extractor,
    default_text_extractor,
    extract_token_usage_from_result,
)

from engine.agentic_graph.state import AgentState
from engine.config import get_settings
from engine.interceptor.embeddings import embedding_service

logger = logging.getLogger(__name__)

NodeFn = Callable[[AgentState], dict]
WATCHED_AGENT_NODES: tuple[str, ...] = ("planner", "researcher", "analyst", "critic")


@dataclass
class PendingLog:
    """In-memory snapshot of a single node execution, flushed to SQLite post-run."""

    run_id: str
    iteration: int
    call_count: int
    node: str
    embedding: list[float] | None
    similarity: float | None
    prompt_tokens: int
    completion_tokens: int
    breaker_state: str | None
    input_text: str
    output_text: str
    timestamp: datetime


@dataclass
class InterceptorContext:
    """
    Per-run observability and circuit-breaker context shared across all graph nodes.

    Uses `agentic_circuit_breaker.CircuitBreaker` with independent per-node FSMs
    across planner, researcher, analyst, and critic.
    """

    run_id: str
    use_circuit_breaker: bool = True
    half_open_threshold: float | None = None
    open_threshold: float | None = None
    similarity_window: int | None = None
    detection_mode: str = "semantic"
    enable_half_open: bool = True
    event_queue: asyncio.Queue[dict[str, object]] | None = None
    event_loop: asyncio.AbstractEventLoop | None = None

    token_accumulator: TokenUsage = field(default_factory=lambda: TokenUsage(0, 0))
    pending_logs: list[PendingLog] = field(default_factory=list)
    _step_seq: int = field(default=0, init=False, repr=False)
    breaker: CircuitBreaker = field(init=False)

    def __post_init__(self) -> None:
        settings = get_settings()
        ho = (
            self.half_open_threshold
            if self.half_open_threshold is not None
            else settings.similarity_half_open
        )
        op = self.open_threshold if self.open_threshold is not None else settings.similarity_open
        win = (
            self.similarity_window
            if self.similarity_window is not None
            else settings.similarity_window
        )

        self.breaker = CircuitBreaker(
            half_open_threshold=ho,
            open_threshold=op,
            similarity_window=win,
            embed_fn=embedding_service.embed,
            on_open="flag" if self.use_circuit_breaker else "observe",
            detection_mode=self.detection_mode,
            enable_half_open=self.enable_half_open,
            watch_nodes=list(WATCHED_AGENT_NODES),
            on_step=self._handle_step_event,
        )

    @property
    def state_machine(self) -> CircuitBreakerStateMachine:
        """Return the researcher FSM (or default FSM) for diagnostic compatibility."""
        tracker = self.breaker._trackers.get("researcher")
        if tracker and tracker.state_machine is not None:
            return tracker.state_machine
        for tr in self.breaker._trackers.values():
            if tr.state_machine is not None:
                return tr.state_machine
        return CircuitBreakerStateMachine(
            half_open_threshold=self.breaker.config.half_open_threshold,
            open_threshold=self.breaker.config.open_threshold,
        )

    def _emit_sse(self, payload: dict[str, object]) -> None:
        if self.event_queue is not None and self.event_loop is not None:
            try:
                self.event_loop.call_soon_threadsafe(self.event_queue.put_nowait, payload)
            except Exception as exc:  # noqa: BLE001
                logger.debug(f"[Interceptor] Failed pushing SSE event: {exc}")

    def emit_node_started(self, node_name: str) -> None:
        """Emit an immediate SSE event as soon as a pipeline node begins executing."""
        self._emit_sse(
            {
                "type": "node_started",
                "run_id": self.run_id,
                "node": node_name,
                "step": self._step_seq + 1,
                "timestamp": datetime.now(UTC).isoformat(),
            }
        )

    def _handle_step_event(self, event: StepEvent) -> None:
        """Record StepEvent from CircuitBreaker into pending_logs and SSE stream."""
        self._step_seq += 1
        self.token_accumulator = self.token_accumulator + event.token_usage

        pending = PendingLog(
            run_id=self.run_id,
            iteration=self._step_seq,
            call_count=event.call_count,
            node=event.node_name,
            embedding=event.embedding,
            similarity=event.similarity,
            prompt_tokens=event.token_usage.prompt_tokens,
            completion_tokens=event.token_usage.completion_tokens,
            breaker_state=event.breaker_state.value,
            input_text=event.input_text[:500],
            output_text=event.output_text[:500],
            timestamp=event.timestamp,
        )
        self.pending_logs.append(pending)

        self._emit_sse(
            {
                "type": "step",
                "run_id": self.run_id,
                "step": self._step_seq,
                "call_count": event.call_count,
                "node": event.node_name,
                "similarity": round(event.similarity, 4) if event.similarity is not None else None,
                "breaker_state": event.breaker_state.value,
                "prompt_tokens": event.token_usage.prompt_tokens,
                "completion_tokens": event.token_usage.completion_tokens,
                "total_tokens": event.token_usage.total_tokens,
                "cumulative_tokens": self.token_accumulator.total_tokens,
                "triggered": event.triggered,
                "input_text": event.input_text[:300],
                "output_text": event.output_text[:400],
                "timestamp": event.timestamp.isoformat(),
            }
        )

    def record_terminal_node(
        self,
        *,
        node_name: str,
        state: AgentState,
        result: dict,
    ) -> None:
        """Record non-breaker terminal nodes (e.g., writer) for complete telemetry."""
        self._step_seq += 1
        usage = extract_token_usage_from_result(result)
        self.token_accumulator = self.token_accumulator + usage
        output_text = default_text_extractor(node_name, result, dict(state))
        input_text = default_input_extractor(node_name, dict(state))
        now = datetime.now(UTC)

        state_label = (
            BreakerState.OPEN.value
            if state.get("circuit_breaker_triggered")
            else BreakerState.CLOSED.value
        )

        self.pending_logs.append(
            PendingLog(
                run_id=self.run_id,
                iteration=self._step_seq,
                call_count=1,
                node=node_name,
                embedding=None,
                similarity=None,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                breaker_state=state_label,
                input_text=input_text[:500],
                output_text=output_text[:500],
                timestamp=now,
            )
        )

        self._emit_sse(
            {
                "type": "step",
                "run_id": self.run_id,
                "step": self._step_seq,
                "call_count": 1,
                "node": node_name,
                "similarity": None,
                "breaker_state": state_label,
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
                "cumulative_tokens": self.token_accumulator.total_tokens,
                "triggered": bool(state.get("circuit_breaker_triggered", False)),
                "input_text": input_text[:300],
                "output_text": output_text[:400],
                "timestamp": now.isoformat(),
            }
        )

    def build_report(self) -> RunReport:
        """Generate the CircuitBreaker RunReport including writer token totals."""
        report = self.breaker.report()
        report.total_tokens = self.token_accumulator
        return report


def wrap_node(node_fn: NodeFn, node_name: str, ctx: InterceptorContext) -> NodeFn:
    """Wrap a reasoning node with CircuitBreaker or a terminal node with telemetry."""

    def notifying_fn(state: AgentState) -> dict:
        ctx.emit_node_started(node_name)
        return node_fn(state)

    notifying_fn.__name__ = getattr(node_fn, "__name__", node_name)

    if node_name in WATCHED_AGENT_NODES:
        return ctx.breaker.watch(notifying_fn, name=node_name)

    def wrapped_terminal(state: AgentState) -> dict:
        result = notifying_fn(state)
        ctx.record_terminal_node(node_name=node_name, state=state, result=result)
        return result

    wrapped_terminal.__name__ = f"observed_{notifying_fn.__name__}"
    return wrapped_terminal


async def flush_pending_logs(ctx: InterceptorContext, db) -> None:
    """Write all accumulated PendingLog entries to SQLite in one async batch."""
    from engine.storage.models import IterationLog

    if not ctx.pending_logs:
        logger.debug("[Interceptor] No pending logs to flush.")
        return

    for entry in ctx.pending_logs:
        log = IterationLog(
            run_id=entry.run_id,
            iteration=entry.iteration,
            call_count=entry.call_count,
            node=entry.node,
            similarity=entry.similarity,
            prompt_tokens=entry.prompt_tokens,
            completion_tokens=entry.completion_tokens,
            breaker_state=entry.breaker_state,
            input_text=entry.input_text,
            output_text=entry.output_text,
            timestamp=entry.timestamp,
        )
        if entry.embedding is not None:
            log.set_embedding(entry.embedding)
        db.add(log)

    await db.flush()
    logger.info(
        f"[Interceptor] Flushed {len(ctx.pending_logs)} log entries to DB "
        f"for run {ctx.run_id[:8]}..."
    )
    ctx.pending_logs.clear()
