"""
Per-node interceptor — wraps individual LangGraph node functions.

Each watched node gets a NodeTracker (holds FSM + embeddings + history)
and a NodeInterceptor (the wrapper that calls the original function and
runs the breaker logic after each call).

Architecture:
  NodeTracker     — per-node mutable state (embeddings, FSM, similarity events)
  NodeInterceptor — the callable wrapper returned by CircuitBreaker.watch()
"""

from __future__ import annotations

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
from .types import BreakerState, SimilarityEvent, StepEvent, TokenUsage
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


class NodeInterceptor:
    """
    Wraps a single LangGraph node function with circuit breaker monitoring.

    On each call:
      1. Check if breaker already fired (on this or another node) → short-circuit
      2. Call the original node function
      3. Extract text from the output
      4. Embed the text
      5. Compute similarity against N-window-back embedding
      6. Update this node's FSM
      7. If OPEN → fire intervention (flag/abort/callback)
      8. Emit StepEvent (if configured) and return result
    """

    def __init__(
        self,
        node_name: str,
        original_fn: Callable[..., dict],
        config: BreakerConfig,
        embedder: EmbeddingService,
        tracker: NodeTracker,
        global_state: dict[str, Any],
        step_history: list[StepEvent] | None = None,
    ) -> None:
        self._node_name = node_name
        self._original_fn = original_fn
        self._config = config
        self._embedder = embedder
        self._tracker = tracker
        self._global = global_state
        self._step_history = step_history
        self._text_extractor = config.text_extractor or default_text_extractor
        self._verifier = HalfOpenVerifier(
            half_open_threshold=config.half_open_threshold,
            open_threshold=config.open_threshold,
            max_iterations=config.max_iterations or 15,
        )

        self.__name__ = getattr(original_fn, "__name__", node_name)
        self.__qualname__ = getattr(original_fn, "__qualname__", node_name)

    def __call__(self, state: dict) -> dict:
        """Execute the wrapped node with circuit breaker monitoring."""
        tracker = self._tracker
        config = self._config

        if self._global.get("triggered"):
            logger.info(
                f"[Interceptor] {self._node_name} skipped — breaker already "
                f"fired on '{self._global.get('source', '?')}'"
            )
            return self._make_flag_result(self._global.get("source", "unknown"))

        if config.max_iterations and tracker.call_count >= config.max_iterations:
            logger.warning(
                f"[Interceptor] {self._node_name} hit max_iterations cap ({config.max_iterations})"
            )
            self._fire_breaker(iteration=tracker.call_count, similarity=1.0)
            return self._make_flag_result(self._node_name)

        result = self._original_fn(state)
        tracker.call_count += 1

        text = self._text_extractor(self._node_name, result, state)
        norm_text = " ".join(text.lower().split()) if text else ""
        if norm_text:
            tracker.normalized_texts.append(norm_text)

        latest_embedding: list[float] | None = None
        if text and config.detection_mode == "semantic":
            try:
                latest_embedding = self._embedder.embed(text)
                tracker.embeddings.append(latest_embedding)
                logger.debug(
                    f"[Interceptor] {self._node_name} | call {tracker.call_count} | "
                    f"embedded {len(text)} chars → dim={len(latest_embedding)}"
                )
            except Exception as e:  # noqa: BLE001
                logger.warning(f"[Interceptor] Embedding failed for {self._node_name}: {e}")
        elif not text:
            logger.debug(
                f"[Interceptor] {self._node_name} | call {tracker.call_count} | "
                "no text extracted — skipping similarity tracking"
            )

        usage = extract_token_usage_from_result(result)
        tracker.token_usage = tracker.token_usage + usage

        sim: float | None = None
        current_state = tracker.current_state
        fired_now = False
        abort_error: CircuitBreakerTripped | None = None

        if config.detection_mode == "exact_match":
            if len(tracker.normalized_texts) >= config.similarity_window + 1:
                recent_window = tracker.normalized_texts[-(config.similarity_window + 1) : -1]
                sim = 1.0 if (norm_text and norm_text in recent_window) else 0.0
        elif len(tracker.embeddings) >= config.similarity_window + 1:
            sim = get_recent_similarity(tracker.embeddings, config.similarity_window)

        if sim is not None and tracker.state_machine is not None:
            current_state = tracker.state_machine.update(sim)

            event = SimilarityEvent(
                iteration=tracker.call_count,
                similarity=sim,
                breaker_state=current_state,
                node_name=self._node_name,
                timestamp=datetime.now(UTC),
            )
            tracker.similarity_history.append(event)

            logger.info(
                f"[Interceptor] {self._node_name} | call {tracker.call_count} | "
                f"mode={config.detection_mode} | sim={sim:.4f} | "
                f"state={current_state.value} | tokens={usage.total_tokens}"
            )

            if current_state == BreakerState.HALF_OPEN:
                self._verifier.verify(
                    similarity=sim,
                    iteration=tracker.call_count,
                    total_tokens_used=tracker.token_usage.total_tokens,
                )

            if current_state == BreakerState.OPEN:
                if config.on_open == "observe":
                    logger.info(
                        f"[Interceptor] SHADOW OPEN | Node: {self._node_name} | "
                        f"Call: {tracker.call_count} | sim={sim:.4f} (observe-only)"
                    )
                else:
                    fired_now = True
                    self._fire_breaker(
                        iteration=tracker.call_count,
                        similarity=sim,
                    )
                    try:
                        result = self._apply_intervention(result, state, sim)
                    except CircuitBreakerTripped as exc:
                        abort_error = exc
        else:
            logger.debug(
                f"[Interceptor] {self._node_name} | call {tracker.call_count} | "
                f"not enough history for comparison "
                f"({len(tracker.normalized_texts)}/{config.similarity_window + 1})"
            )

        self._emit_step_event(
            state=state,
            output_text=text,
            embedding=latest_embedding,
            similarity=sim,
            breaker_state=current_state,
            token_usage=usage,
            triggered=fired_now or bool(self._global.get("triggered")),
        )

        if abort_error is not None:
            raise abort_error

        return result

    def _emit_step_event(
        self,
        *,
        state: dict,
        output_text: str,
        embedding: list[float] | None,
        similarity: float | None,
        breaker_state: BreakerState,
        token_usage: TokenUsage,
        triggered: bool,
    ) -> None:
        step_event = StepEvent(
            node_name=self._node_name,
            call_count=self._tracker.call_count,
            similarity=similarity,
            breaker_state=breaker_state,
            token_usage=token_usage,
            input_text=default_input_extractor(self._node_name, state),
            output_text=output_text[:1000] if output_text else "",
            embedding=embedding,
            triggered=triggered,
            timestamp=datetime.now(UTC),
        )
        if self._step_history is not None:
            self._step_history.append(step_event)
        if self._config.on_step is not None:
            try:
                self._config.on_step(step_event)
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"[Interceptor] on_step callback failed: {exc}")

    def _fire_breaker(self, iteration: int, similarity: float) -> None:
        """Record that this node fired the global breaker."""
        self._global["triggered"] = True
        self._global["source"] = self._node_name
        self._global["iteration"] = iteration
        self._global["similarity"] = similarity

        logger.warning(
            f"[Interceptor] CIRCUIT BREAKER OPEN | "
            f"Node: {self._node_name} | "
            f"Call: {iteration} | "
            f"Similarity: {similarity:.4f}"
        )

    def _apply_intervention(self, result: dict, state: dict, similarity: float) -> dict:
        """Apply the configured intervention strategy."""
        on_open = self._config.on_open

        if on_open == "flag":
            result = dict(result)
            result["circuit_breaker_triggered"] = True
            result["circuit_breaker_source"] = self._node_name
            return result

        elif on_open == "abort":
            raise CircuitBreakerTripped(
                node_name=self._node_name,
                similarity=similarity,
                iteration=self._tracker.call_count,
            )

        elif callable(on_open):
            return on_open(state, result, self._node_name)

        return result

    def _make_flag_result(self, source: str) -> dict:
        """Create a minimal result dict with the breaker flag set."""
        return {
            "circuit_breaker_triggered": True,
            "circuit_breaker_source": source,
        }
