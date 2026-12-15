"""
CircuitBreaker — the main user-facing class.

Supports synchronous and asynchronous LangGraph nodes, full-graph wrapping,
and concurrency-safe per-request sessions via `with cb.session() as session:`.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import logging
import time
from collections.abc import Callable
from typing import Any, Self

from .config import BreakerConfig
from .embeddings import EmbeddingService
from .interceptor import (
    NodeInterceptor,
    RunSessionState,
    is_async_callable,
    make_watched_callable,
)
from .types import RunReport, StepEvent

logger = logging.getLogger(__name__)


class BreakerSession:
    """
    Isolated execution scope for one graph invocation on a shared CircuitBreaker.

    Safe across concurrent `asyncio` tasks and worker threads via `ContextVar`:
        with cb.session() as session:
            result = await protected_graph.ainvoke({"query": q})
            report = session.report()
    """

    def __init__(
        self,
        breaker: CircuitBreaker,
        watched_nodes: tuple[str, ...],
    ) -> None:
        self._breaker = breaker
        self._state = RunSessionState(start_time=time.time())
        for name in watched_nodes:
            self._state.get_or_create_tracker(name, breaker.config)
        self._token: contextvars.Token[RunSessionState | None] | None = None

    def __enter__(self) -> Self:
        self._token = self._breaker._active_session.set(self._state)
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self._breaker._last_report = self.report()
        if self._token is not None:
            self._breaker._active_session.reset(self._token)
            self._token = None

    async def __aenter__(self) -> Self:
        return self.__enter__()

    async def __aexit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.__exit__(exc_type, exc_val, exc_tb)

    def report(self) -> RunReport:
        """Build a RunReport isolated strictly to this session."""
        return self._state.build_report(time.time())

    @property
    def step_history(self) -> list[StepEvent]:
        """Chronological StepEvents emitted inside this session."""
        return list(self._state.step_history)

    @property
    def is_triggered(self) -> bool:
        """True if the circuit breaker fired inside this session."""
        return bool(self._state.global_state.get("triggered", False))

    @property
    def triggered_by(self) -> str | None:
        """Culprit node name that triggered the breaker inside this session."""
        src = self._state.global_state.get("source")
        return str(src) if src is not None else None


class CircuitBreaker:
    """
    Detects and interrupts semantic thrashing loops in LangGraph multi-agent pipelines.

    Wrap individual nodes (`cb.watch(fn)`) or an entire graph (`cb.wrap(graph)`),
    and use `cb.session()` when handling concurrent requests against a shared graph.
    """

    def __init__(self, **kwargs: Any) -> None:
        self._config = BreakerConfig(**kwargs)
        self._config.validate()

        self._embedder = EmbeddingService(
            model_name=self._config.embedding_model,
            custom_fn=self._config.embed_fn,
        )

        self._default_state = RunSessionState()
        # Keep compatibility attributes pointing at the default run state
        self._trackers = self._default_state.trackers
        self._global_state = self._default_state.global_state
        self._step_history = self._default_state.step_history
        self._active_session: contextvars.ContextVar[RunSessionState | None] = (
            contextvars.ContextVar(f"acb_session_{id(self)}", default=None)
        )
        self._watched_names: list[str] = []
        self._last_report: RunReport | None = None

    def _current_state(self) -> RunSessionState:
        """Return the ContextVar-isolated session state if active, else instance default."""
        return self._active_session.get() or self._default_state

    @property
    def step_history(self) -> list[StepEvent]:
        """Chronological list of step events emitted during the current run/session."""
        return list(self._current_state().step_history)

    @property
    def config(self) -> BreakerConfig:
        """The active configuration."""
        return self._config

    @property
    def last_run(self) -> RunReport | None:
        """Report for the most recent completed run or closed session."""
        return self._last_report

    def session(self) -> BreakerSession:
        """
        Return a context manager isolating telemetry for one concurrent execution.

        Works with both `with cb.session():` and `async with cb.session():`.
        """
        return BreakerSession(self, tuple(self._watched_names))

    def watch(
        self,
        node_fn: Callable[..., Any],
        name: str | None = None,
    ) -> Callable[..., Any]:
        """
        Wrap a synchronous or asynchronous LangGraph node function with monitoring.

        Preserves function signature and coroutine semantics so `inspect.signature`
        and `inspect.iscoroutinefunction` work identically inside LangGraph.
        """
        node_name = name or getattr(node_fn, "__name__", f"node_{len(self._watched_names)}")

        if self._config.watch_nodes is not None and node_name not in self._config.watch_nodes:
            logger.debug(f"[CircuitBreaker] Skipping {node_name} — not in watch_nodes")
            return node_fn

        if self._default_state.start_time is None:
            self._default_state.start_time = time.time()

        if node_name not in self._watched_names:
            self._watched_names.append(node_name)

        tracker = self._default_state.get_or_create_tracker(node_name, self._config)
        interceptor = NodeInterceptor(
            node_name=node_name,
            original_fn=node_fn,
            config=self._config,
            embedder=self._embedder,
            tracker=tracker,
            global_state=self._default_state.global_state,
            step_history=self._default_state.step_history,
            state_resolver=self._current_state,
        )

        logger.info(
            f"[CircuitBreaker] Watching node '{node_name}' | "
            f"thresholds: HALF_OPEN>={self._config.half_open_threshold}, "
            f"OPEN>={self._config.open_threshold} | "
            f"window={self._config.similarity_window}"
        )
        return make_watched_callable(node_fn, interceptor)

    def _wrap_runnable(self, runnable: Any, node_name: str) -> None:
        """Wrap sync `.func` and/or async `.afunc` on a LangGraph RunnableCallable."""
        func = getattr(runnable, "func", None)
        afunc = getattr(runnable, "afunc", None)

        if func is not None:
            watched_sync = self.watch(func, name=node_name)
            runnable.func = watched_sync
            # Sync LangGraph nodes populate afunc with run_in_executor(None, orig_func);
            # replace afunc too so await graph.ainvoke(...) cannot bypass the breaker.
            if afunc is not None:

                @functools.wraps(watched_sync)
                async def watched_executor(*args: Any, **kwargs: Any) -> Any:
                    return await asyncio.to_thread(watched_sync, *args, **kwargs)

                runnable.afunc = watched_executor
            return

        if afunc is not None:
            if is_async_callable(afunc):
                runnable.afunc = self.watch(afunc, name=node_name)
            else:
                watched_callable = self.watch(afunc, name=node_name)
                runnable.afunc = watched_callable

    def wrap(self, graph: Any) -> Any:
        """
        Wrap a compiled LangGraph graph or StateGraph builder with circuit breaker monitoring.

        Automatically wraps every node (or those listed in `watch_nodes`) for both
        synchronous `invoke()` and asynchronous `ainvoke()` execution.
        """
        if not hasattr(graph, "nodes") or not isinstance(graph.nodes, dict):
            raise TypeError(
                f"Expected a LangGraph StateGraph or CompiledStateGraph, got {type(graph).__name__}"
            )

        is_builder = hasattr(graph, "compile")
        for node_name, node_obj in list(graph.nodes.items()):
            if node_name.startswith("__"):
                continue
            if self._config.watch_nodes is not None and node_name not in self._config.watch_nodes:
                continue

            if is_builder:
                runnable = getattr(node_obj, "runnable", None)
                if runnable is not None:
                    self._wrap_runnable(runnable, node_name)
            else:
                bound = getattr(node_obj, "bound", None)
                if bound is not None and (
                    getattr(bound, "func", None) is not None
                    or getattr(bound, "afunc", None) is not None
                ):
                    self._wrap_runnable(bound, node_name)
                elif callable(bound):
                    node_obj.bound = self.watch(bound, name=node_name)

        return graph

    def report(self) -> RunReport:
        """Generate a RunReport for the active session or default run."""
        return self._current_state().build_report(time.time())

    def reset(self) -> RunReport:
        """Save the current default run report and reset state for a fresh sequential run."""
        self._last_report = self._default_state.build_report(time.time())

        for tracker in self._default_state.trackers.values():
            tracker.reset()

        self._default_state.global_state.clear()
        self._default_state.step_history.clear()
        self._default_state.start_time = time.time()

        logger.info("[CircuitBreaker] Reset — ready for new run.")
        return self._last_report

    @property
    def is_triggered(self) -> bool:
        """True if the circuit breaker fired during the active run/session."""
        return bool(self._current_state().global_state.get("triggered", False))

    @property
    def triggered_by(self) -> str | None:
        """Name of the node that triggered the breaker in the active run/session."""
        src = self._current_state().global_state.get("source")
        return str(src) if src is not None else None

    def __repr__(self) -> str:
        return (
            f"CircuitBreaker("
            f"watching={self._watched_names}, "
            f"triggered={self.is_triggered}, "
            f"window={self._config.similarity_window}, "
            f"thresholds=[{self._config.half_open_threshold}, "
            f"{self._config.open_threshold}])"
        )
