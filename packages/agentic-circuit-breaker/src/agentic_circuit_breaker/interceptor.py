"""
Per-node interceptor — wraps individual sync or async LangGraph node functions.

Each watched node gets a NodeTracker (holds FSM + embeddings + history)
inside the active RunSessionState, enabling per-node thrashing diagnostics
and safe concurrency across requests via `CircuitBreaker.session()`.
"""

from __future__ import annotations

import functools
import inspect
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from ._utils import (
    default_input_extractor,
    default_text_extractor,
    extract_token_usage_from_result,
)
from .config import BreakerConfig
from .embeddings import EmbeddingService
from .intervention import CircuitBreakerTripped
from .similarity import get_recent_similarity
from .state_machine import CircuitBreakerStateMachine
from .types import BreakerState, NodeReport, RunReport, SimilarityEvent, StepEvent, TokenUsage
from .verifier import HalfOpenVerifier

logger = logging.getLogger(__name__)


@dataclass
class NodeTracker:
    """
    Per-node mutable state accumulated during a pipeline run.

    Each watched node has its own NodeTracker with its own FSM instance,
    embedding history, and similarity events — enabling per-node
    thrashing diagnostics.
    """

    node_name: str
    """Name of the graph node being tracked."""

    call_count: int = 0
    """How many times this node has been invoked in this run."""

    embeddings: list[list[float]] = field(default_factory=list)
    """Chronological list of output embeddings (oldest first)."""

    normalized_texts: list[str] = field(default_factory=list)
    """Chronological list of normalized text outputs (for exact-match baseline)."""

    similarity_history: list[SimilarityEvent] = field(default_factory=list)
    """Similarity measurements for this node."""

    token_usage: TokenUsage = field(default_factory=TokenUsage)
    """Accumulated token usage for this node."""

    state_machine: CircuitBreakerStateMachine | None = None
    """This node's independent FSM instance."""

    @property
    def current_state(self) -> BreakerState:
        if self.state_machine is None:
            return BreakerState.CLOSED
        return self.state_machine.current_state

    @property
    def is_thrashing(self) -> bool:
        """True if this node's FSM has reached OPEN."""
        return self.current_state == BreakerState.OPEN or any(
            e.breaker_state == BreakerState.OPEN for e in self.similarity_history
        )

    @property
    def max_similarity(self) -> float:
        """Highest similarity score observed."""
        if not self.similarity_history:
            return 0.0
        return max(e.similarity for e in self.similarity_history)

    def reset(self) -> None:
        """Clear all accumulated state for a new run."""
        self.call_count = 0
        self.embeddings.clear()
        self.normalized_texts.clear()
        self.similarity_history.clear()
        self.token_usage = TokenUsage()
        if self.state_machine is not None:
            self.state_machine.reset()


@dataclass
class RunSessionState:
    """Mutable per-run state container isolated by ContextVar when inside a session."""

    trackers: dict[str, NodeTracker] = field(default_factory=dict)
    global_state: dict[str, Any] = field(default_factory=dict)
    step_history: list[StepEvent] = field(default_factory=list)
    start_time: float | None = None

    def get_or_create_tracker(self, node_name: str, config: BreakerConfig) -> NodeTracker:
        """Return existing NodeTracker or create a fresh one for this session."""
        tracker = self.trackers.get(node_name)
        if tracker is None:
            tracker = NodeTracker(
                node_name=node_name,
                state_machine=CircuitBreakerStateMachine(
                    half_open_threshold=config.half_open_threshold,
                    open_threshold=config.open_threshold,
                    enable_half_open=config.enable_half_open,
                ),
            )
            self.trackers[node_name] = tracker
        return tracker

    def build_report(self, now: float) -> RunReport:
        """Compile a RunReport from accumulated session telemetry."""
        duration_ms = (now - self.start_time) * 1000.0 if self.start_time is not None else 0.0
        node_reports: dict[str, NodeReport] = {}
        total_tokens = TokenUsage()

        for name, tracker in self.trackers.items():
            node_reports[name] = NodeReport(
                node_name=name,
                call_count=tracker.call_count,
                similarity_history=list(tracker.similarity_history),
                token_usage=tracker.token_usage,
                final_state=tracker.current_state,
            )
            total_tokens = total_tokens + tracker.token_usage

        return RunReport(
            breaker_triggered=bool(self.global_state.get("triggered", False)),
            triggered_by=self.global_state.get("source"),
            trigger_iteration=self.global_state.get("iteration"),
            node_reports=node_reports,
            total_tokens=total_tokens,
            duration_ms=duration_ms,
        )


def is_async_callable(fn: object) -> bool:
    """Return True if `fn` is a coroutine function or callable with async `__call__`."""
    if inspect.iscoroutinefunction(fn):
        return True
    if callable(fn) and not inspect.isfunction(fn) and not inspect.ismethod(fn):
        return inspect.iscoroutinefunction(type(fn).__call__)
    return False


class NodeInterceptor:
    """
    Wraps a single LangGraph node function (sync or async) with circuit breaker monitoring.

    On each call:
      1. Resolve active RunSessionState (concurrent ContextVar session or instance default)
      2. Short-circuit if breaker already fired or max_iterations reached
      3. Call original function (sync or await coroutine)
      4. Extract text, embed, and compare against N-window-back vector
      5. Update per-node FSM and apply configured intervention strategy
      6. Emit StepEvent and invoke optional on_step callback
    """

    def __init__(
        self,
        node_name: str,
        original_fn: Callable[..., Any],
        config: BreakerConfig,
        embedder: EmbeddingService,
        tracker: NodeTracker | None = None,
        global_state: dict[str, Any] | None = None,
        step_history: list[StepEvent] | None = None,
        state_resolver: Callable[[], RunSessionState] | None = None,
    ) -> None:
        self._node_name = node_name
        self._original_fn = original_fn
        self._config = config
        self._embedder = embedder
        self._fallback_state = RunSessionState(
            trackers={node_name: tracker} if tracker is not None else {},
            global_state=global_state if global_state is not None else {},
            step_history=step_history if step_history is not None else [],
        )
        self._state_resolver = state_resolver
        self._text_extractor = config.text_extractor or default_text_extractor
        self._verifier = HalfOpenVerifier(
            half_open_threshold=config.half_open_threshold,
            open_threshold=config.open_threshold,
            max_iterations=config.max_iterations or 15,
        )

        self.__name__ = getattr(original_fn, "__name__", node_name)
        self.__qualname__ = getattr(original_fn, "__qualname__", node_name)

    def _resolve_session(self) -> RunSessionState:
        if self._state_resolver is not None:
            return self._state_resolver()
        return self._fallback_state

    def _prepare_call(self, session: RunSessionState) -> tuple[NodeTracker, dict[str, Any] | None]:
        tracker = session.get_or_create_tracker(self._node_name, self._config)

        if session.global_state.get("triggered"):
            logger.info(
                f"[Interceptor] {self._node_name} skipped — breaker already "
                f"fired on '{session.global_state.get('source', '?')}'"
            )
            return tracker, self._make_flag_result(
                str(session.global_state.get("source", "unknown"))
            )

        if self._config.max_iterations and tracker.call_count >= self._config.max_iterations:
            logger.warning(
                f"[Interceptor] {self._node_name} hit max_iterations cap "
                f"({self._config.max_iterations})"
            )
            self._fire_breaker(session, iteration=tracker.call_count, similarity=1.0)
            return tracker, self._make_flag_result(self._node_name)

        return tracker, None

    def _finalize_call(
        self,
        session: RunSessionState,
        tracker: NodeTracker,
        state: dict[str, Any],
        result: Any,
    ) -> Any:
        tracker.call_count += 1
        result_dict = result if isinstance(result, dict) else {}

        text = self._text_extractor(self._node_name, result_dict, state)
        norm_text = " ".join(text.lower().split()) if text else ""
        if norm_text:
            tracker.normalized_texts.append(norm_text)

        latest_embedding: list[float] | None = None
        if text and self._config.detection_mode == "semantic":
            try:
                latest_embedding = self._embedder.embed(text)
                tracker.embeddings.append(latest_embedding)
                logger.debug(
                    f"[Interceptor] {self._node_name} | call {tracker.call_count} | "
                    f"embedded {len(text)} chars -> dim={len(latest_embedding)}"
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"[Interceptor] Embedding failed for {self._node_name}: {exc}")
        elif not text:
            logger.debug(
                f"[Interceptor] {self._node_name} | call {tracker.call_count} | "
                "no text extracted — skipping similarity tracking"
            )

        usage = extract_token_usage_from_result(result_dict)
        tracker.token_usage = tracker.token_usage + usage

        sim: float | None = None
        current_state = tracker.current_state
        fired_now = False
        abort_error: CircuitBreakerTripped | None = None

        if self._config.detection_mode == "exact_match":
            if len(tracker.normalized_texts) >= self._config.similarity_window + 1:
                recent_window = tracker.normalized_texts[-(self._config.similarity_window + 1) : -1]
                sim = 1.0 if (norm_text and norm_text in recent_window) else 0.0
        elif len(tracker.embeddings) >= self._config.similarity_window + 1:
            sim = get_recent_similarity(tracker.embeddings, self._config.similarity_window)

        if sim is not None and tracker.state_machine is not None:
            current_state = tracker.state_machine.update(sim)
            tracker.similarity_history.append(
                SimilarityEvent(
                    iteration=tracker.call_count,
                    similarity=sim,
                    breaker_state=current_state,
                    node_name=self._node_name,
                    timestamp=datetime.now(UTC),
                )
            )
            logger.info(
                f"[Interceptor] {self._node_name} | call {tracker.call_count} | "
                f"mode={self._config.detection_mode} | sim={sim:.4f} | "
                f"state={current_state.value} | tokens={usage.total_tokens}"
            )

            if current_state == BreakerState.HALF_OPEN:
                self._verifier.verify(
                    similarity=sim,
                    iteration=tracker.call_count,
                    total_tokens_used=tracker.token_usage.total_tokens,
                )

            if current_state == BreakerState.OPEN:
                if self._config.on_open == "observe":
                    logger.info(
                        f"[Interceptor] SHADOW OPEN | Node: {self._node_name} | "
                        f"Call: {tracker.call_count} | sim={sim:.4f} (observe-only)"
                    )
                else:
                    fired_now = True
                    self._fire_breaker(session, iteration=tracker.call_count, similarity=sim)
                    try:
                        result = self._apply_intervention(result_dict, state, sim)
                    except CircuitBreakerTripped as exc:
                        abort_error = exc
        else:
            logger.debug(
                f"[Interceptor] {self._node_name} | call {tracker.call_count} | "
                "not enough history for comparison "
                f"({len(tracker.normalized_texts)}/{self._config.similarity_window + 1})"
            )

        self._emit_step_event(
            session=session,
            tracker=tracker,
            state=state,
            output_text=text,
            embedding=latest_embedding,
            similarity=sim,
            breaker_state=current_state,
            token_usage=usage,
            triggered=fired_now or bool(session.global_state.get("triggered")),
        )

        if abort_error is not None:
            raise abort_error

        return result

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Execute a synchronous wrapped node with circuit breaker monitoring."""
        session = self._resolve_session()
        tracker, early_result = self._prepare_call(session)
        if early_result is not None:
            return early_result

        state = args[0] if args and isinstance(args[0], dict) else kwargs.get("state", {})
        result = self._original_fn(*args, **kwargs)
        if inspect.isawaitable(result):
            raise TypeError(
                f"Node '{self._node_name}' returned a coroutine when invoked synchronously. "
                "Await the graph (`await graph.ainvoke(...)`) for async nodes."
            )
        return self._finalize_call(session, tracker, state, result)

    async def acall(self, *args: Any, **kwargs: Any) -> Any:
        """Execute an asynchronous wrapped node with circuit breaker monitoring."""
        session = self._resolve_session()
        tracker, early_result = self._prepare_call(session)
        if early_result is not None:
            return early_result

        state = args[0] if args and isinstance(args[0], dict) else kwargs.get("state", {})
        raw = self._original_fn(*args, **kwargs)
        result = await raw if inspect.isawaitable(raw) else raw
        return self._finalize_call(session, tracker, state, result)

    def _emit_step_event(
        self,
        *,
        session: RunSessionState,
        tracker: NodeTracker,
        state: dict[str, Any],
        output_text: str,
        embedding: list[float] | None,
        similarity: float | None,
        breaker_state: BreakerState,
        token_usage: TokenUsage,
        triggered: bool,
    ) -> None:
        step_event = StepEvent(
            node_name=self._node_name,
            call_count=tracker.call_count,
            similarity=similarity,
            breaker_state=breaker_state,
            token_usage=token_usage,
            input_text=default_input_extractor(self._node_name, state),
            output_text=output_text[:1000] if output_text else "",
            embedding=embedding,
            triggered=triggered,
            timestamp=datetime.now(UTC),
        )
        session.step_history.append(step_event)
        if self._config.on_step is not None:
            try:
                self._config.on_step(step_event)
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"[Interceptor] on_step callback failed: {exc}")

    def _fire_breaker(self, session: RunSessionState, *, iteration: int, similarity: float) -> None:
        """Record that this node fired the global breaker in the active session."""
        session.global_state["triggered"] = True
        session.global_state["source"] = self._node_name
        session.global_state["iteration"] = iteration
        session.global_state["similarity"] = similarity

        logger.warning(
            f"[Interceptor] CIRCUIT BREAKER OPEN | "
            f"Node: {self._node_name} | "
            f"Call: {iteration} | "
            f"Similarity: {similarity:.4f}"
        )

    def _apply_intervention(
        self,
        result: dict[str, Any],
        state: dict[str, Any],
        similarity: float,
    ) -> dict[str, Any]:
        """Apply the configured intervention strategy."""
        on_open = self._config.on_open

        if on_open == "flag":
            flagged = dict(result)
            flagged["circuit_breaker_triggered"] = True
            flagged["circuit_breaker_source"] = self._node_name
            return flagged

        if on_open == "abort":
            raise CircuitBreakerTripped(
                node_name=self._node_name,
                similarity=similarity,
                iteration=self._resolve_session()
                .get_or_create_tracker(self._node_name, self._config)
                .call_count,
            )

        if callable(on_open):
            return on_open(state, result, self._node_name)

        return result

    def _make_flag_result(self, source: str) -> dict[str, Any]:
        """Create a minimal result dict with the breaker flag set."""
        return {
            "circuit_breaker_triggered": True,
            "circuit_breaker_source": source,
        }


def make_watched_callable(
    original_fn: Callable[..., Any],
    interceptor: NodeInterceptor,
) -> Callable[..., Any]:
    """Return a sync or async wrapper matching `original_fn` while preserving signature."""
    if is_async_callable(original_fn):

        @functools.wraps(original_fn)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            return await interceptor.acall(*args, **kwargs)

        async_wrapper.interceptor = interceptor  # type: ignore[attr-defined]
        return async_wrapper

    @functools.wraps(original_fn)
    def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
        return interceptor(*args, **kwargs)

    sync_wrapper.interceptor = interceptor  # type: ignore[attr-defined]
    return sync_wrapper
