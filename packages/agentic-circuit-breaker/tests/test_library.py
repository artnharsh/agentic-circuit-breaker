"""
Unit and integration tests for the agentic-circuit-breaker library.
"""

from __future__ import annotations

from typing import TypedDict

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from agentic_circuit_breaker import (
    BreakerConfig,
    BreakerState,
    CircuitBreaker,
    CircuitBreakerStateMachine,
    CircuitBreakerTripped,
    StepEvent,
    compute_cosine_similarity,
    get_recent_similarity,
)

# ── Cosine Similarity Tests ───────────────────────────────────────────────────


class TestSimilarity:
    def test_identical_vectors(self):
        v = [1.0, 2.0, 3.0]
        sim = compute_cosine_similarity(v, v)
        assert abs(sim - 1.0) < 1e-6

    def test_orthogonal_vectors(self):
        v1 = [1.0, 0.0]
        v2 = [0.0, 1.0]
        sim = compute_cosine_similarity(v1, v2)
        assert abs(sim) < 1e-6

    def test_empty_vectors_raise(self):
        with pytest.raises(ValueError, match="empty vectors"):
            compute_cosine_similarity([], [1.0])

    def test_mismatched_dimensions_raise(self):
        with pytest.raises(ValueError, match="mismatch"):
            compute_cosine_similarity([1.0, 2.0], [1.0])

    def test_zero_vector_returns_zero(self):
        assert compute_cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0

    def test_get_recent_similarity_window(self):
        embeddings = [
            [1.0, 0.0],  # 0
            [0.0, 1.0],  # 1
            [1.0, 0.0],  # 2 (same as 0)
        ]
        # window = 1: compares idx 2 and idx 1 -> [1, 0] vs [0, 1] -> 0.0
        assert abs(get_recent_similarity(embeddings, window=1) - 0.0) < 1e-6

        # window = 2: compares idx 2 and idx 0 -> [1, 0] vs [1, 0] -> 1.0
        assert abs(get_recent_similarity(embeddings, window=2) - 1.0) < 1e-6

        # window = 3: not enough embeddings
        assert get_recent_similarity(embeddings, window=3) is None


# ── State Machine Tests ───────────────────────────────────────────────────────


class TestStateMachine:
    def test_state_machine_transitions(self):
        fsm = CircuitBreakerStateMachine(half_open_threshold=0.85, open_threshold=0.95)
        assert fsm.current_state == BreakerState.CLOSED

        # Low similarity stays CLOSED
        assert fsm.update(0.50) == BreakerState.CLOSED

        # Moderate-high similarity enters HALF_OPEN
        assert fsm.update(0.88) == BreakerState.HALF_OPEN

        # High similarity escalates from HALF_OPEN to OPEN
        assert fsm.update(0.89) == BreakerState.OPEN

        # Direct jump to OPEN on very high similarity
        fsm.reset()
        assert fsm.current_state == BreakerState.CLOSED
        assert fsm.update(0.97) == BreakerState.OPEN

    def test_half_open_recovery(self):
        fsm = CircuitBreakerStateMachine(half_open_threshold=0.85, open_threshold=0.95)
        fsm.update(0.88)
        assert fsm.current_state == BreakerState.HALF_OPEN

        # Agent diversifies output -> recovers to CLOSED
        fsm.update(0.30)
        assert fsm.current_state == BreakerState.CLOSED


# ── Config Validation Tests ───────────────────────────────────────────────────


class TestBreakerConfig:
    def test_valid_config(self):
        cfg = BreakerConfig(half_open_threshold=0.80, open_threshold=0.90)
        cfg.validate()

    def test_invalid_thresholds(self):
        with pytest.raises(ValueError):
            BreakerConfig(half_open_threshold=0.95, open_threshold=0.85).validate()

        with pytest.raises(ValueError):
            BreakerConfig(half_open_threshold=-0.1).validate()

    def test_invalid_intervention(self):
        with pytest.raises(ValueError):
            BreakerConfig(on_open="invalid_strategy").validate()


# ── CircuitBreaker Execution & Per-Node Observability Tests ────────────────────


class TestCircuitBreakerObservability:
    def test_per_node_thrashing_localization(self):
        """
        Simulate a multi-agent system where:
          - researcher produces repeated outputs (thrashing)
          - critic produces varied outputs (not thrashing)
        Verify that the breaker identifies 'researcher' as the culprit.
        """

        # Custom deterministic embedder for fast, reproducible testing
        def mock_embed(text: str) -> list[float]:
            if "repetitive research" in text:
                return [1.0, 0.0]  # identical vector every time
            elif "critique_1" in text:
                return [0.0, 1.0]
            elif "critique_2" in text:
                return [0.0, -1.0]
            elif "critique_3" in text:
                return [0.707, 0.707]
            return [0.5, 0.5]

        cb = CircuitBreaker(
            half_open_threshold=0.85,
            open_threshold=0.95,
            similarity_window=1,  # immediate N vs N-1 comparison
            embed_fn=mock_embed,
            on_open="flag",
        )

        researcher_calls = 0
        critic_calls = 0

        def researcher_node(state: dict) -> dict:
            nonlocal researcher_calls
            researcher_calls += 1
            return {
                "research_notes": f"repetitive research {1}",  # same text
                "call_count": researcher_calls,
            }

        def critic_node(state: dict) -> dict:
            nonlocal critic_calls
            critic_calls += 1
            return {
                "critique": f"critique_{critic_calls}",  # varying text
            }

        watched_researcher = cb.watch(researcher_node, name="researcher")
        watched_critic = cb.watch(critic_node, name="critic")

        state = {}
        # Iteration 1
        res1 = watched_researcher(state)
        crit1 = watched_critic(res1)
        assert not cb.is_triggered

        # Iteration 2
        res2 = watched_researcher(crit1)
        _ = watched_critic(res2)
        # researcher produced identical output twice -> sim=1.0 -> OPEN
        assert cb.is_triggered
        assert cb.triggered_by == "researcher"

        # Report checks
        report = cb.report()
        assert report.breaker_triggered is True
        assert report.triggered_by == "researcher"
        assert "researcher" in report.thrashing_nodes
        assert "critic" not in report.thrashing_nodes
        assert report.node_reports["researcher"].is_thrashing is True
        assert report.node_reports["critic"].is_thrashing is False

        # Summary output checks
        summary_text = report.summary()
        assert "TRIGGERED at iteration" in summary_text
        assert "researcher" in summary_text
        assert "THRASHING" in summary_text


# ── LangGraph Integration Tests ───────────────────────────────────────────────


class AgentState(TypedDict):
    notes: str
    feedback: str
    circuit_breaker_triggered: bool
    circuit_breaker_source: str


class TestLangGraphIntegration:
    def test_wrap_langgraph_workflow(self):
        """Test wrapping a LangGraph StateGraph and intercepting thrashing."""

        def mock_embed(text: str) -> list[float]:
            if "stuck" in text:
                return [1.0, 0.0]
            return [0.0, 1.0]

        cb = CircuitBreaker(
            half_open_threshold=0.85,
            open_threshold=0.95,
            similarity_window=1,
            embed_fn=mock_embed,
            on_open="flag",
        )

        iter_counter = {"researcher": 0, "critic": 0}

        def researcher(state: AgentState) -> dict:
            iter_counter["researcher"] += 1
            return {"notes": "stuck research"}

        def critic(state: AgentState) -> dict:
            iter_counter["critic"] += 1
            return {"feedback": f"feedback_{iter_counter['critic']}"}

        workflow = StateGraph(AgentState)
        workflow.add_node("researcher", researcher)
        workflow.add_node("critic", critic)
        workflow.add_edge(START, "researcher")
        workflow.add_edge("researcher", "critic")

        def route_critic(state: AgentState) -> str:
            if state.get("circuit_breaker_triggered"):
                return END
            if iter_counter["researcher"] >= 3:
                return END
            return "researcher"

        workflow.add_conditional_edges(
            "critic", route_critic, {"researcher": "researcher", END: END}
        )

        compiled_graph = workflow.compile()
        protected_graph = cb.wrap(compiled_graph)

        result = protected_graph.invoke(
            {
                "notes": "",
                "feedback": "",
                "circuit_breaker_triggered": False,
                "circuit_breaker_source": "",
            }
        )

        assert result.get("circuit_breaker_triggered") is True
        assert result.get("circuit_breaker_source") == "researcher"
        assert cb.triggered_by == "researcher"

    def test_abort_strategy(self):
        """Test on_open='abort' raises CircuitBreakerTripped."""
        cb = CircuitBreaker(
            open_threshold=0.90,
            similarity_window=1,
            embed_fn=lambda t: [1.0, 0.0],
            on_open="abort",
        )

        def node(s: dict) -> dict:
            return {"output": "loop"}

        watched = cb.watch(node, name="agent_x")
        watched({})  # 1st call
        with pytest.raises(CircuitBreakerTripped) as exc_info:
            watched({})  # 2nd call -> sim=1.0 >= 0.90 -> raises

        assert exc_info.value.node_name == "agent_x"

    def test_observe_mode_and_on_step_callback(self):
        """Shadow 'observe' mode tracks FSM transitions and StepEvents without intervening."""
        events: list[StepEvent] = []
        cb = CircuitBreaker(
            half_open_threshold=0.85,
            open_threshold=0.95,
            similarity_window=1,
            embed_fn=lambda t: [1.0, 0.0],
            on_open="observe",
            on_step=events.append,
        )

        def node(s: dict) -> dict:
            return {
                "research_notes": "same notes",
                "messages": [
                    AIMessage(
                        content="tool call",
                        usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                    ),
                    ToolMessage(content="tool output", tool_call_id="c1"),
                    AIMessage(
                        content="final notes",
                        usage_metadata={
                            "input_tokens": 20,
                            "output_tokens": 15,
                            "total_tokens": 35,
                        },
                    ),
                ],
            }

        watched = cb.watch(node, name="researcher")
        r1 = watched({})
        r2 = watched({})

        assert r1.get("circuit_breaker_triggered") is None
        assert r2.get("circuit_breaker_triggered") is None
        assert cb.is_triggered is False
        assert len(events) == 2
        assert events[0].similarity is None
        assert events[1].similarity == pytest.approx(1.0)
        assert events[1].breaker_state == BreakerState.OPEN
        assert events[1].triggered is False
        assert events[0].token_usage.prompt_tokens == 30
        assert events[0].token_usage.completion_tokens == 20
        assert cb.report().node_reports["researcher"].is_thrashing is True

    def test_exact_match_misses_paraphrases_while_semantic_catches(self):
        """Exact-match baseline catches identical repeats but misses paraphrased loops."""
        cb_exact = CircuitBreaker(
            similarity_window=1,
            detection_mode="exact_match",
            on_open="flag",
        )
        paraphrases = [
            "The documents lack the exact per-country tonnage requested.",
            "Available passages do not contain country-by-country tonnage figures.",
        ]
        idx = 0

        def paraphrasing_node(state: dict) -> dict:
            nonlocal idx
            out = {"research_notes": paraphrases[idx % len(paraphrases)]}
            idx += 1
            return out

        watched_exact = cb_exact.watch(paraphrasing_node, name="researcher")
        watched_exact({})
        res_exact = watched_exact({})
        assert res_exact.get("circuit_breaker_triggered") is not True
        assert cb_exact.is_triggered is False

        # On identical strings, exact_match triggers
        cb_exact.reset()
        res_repeat_1 = watched_exact({"force": True})
        assert res_repeat_1.get("circuit_breaker_triggered") is not True

        def static_node(state: dict) -> dict:
            return {"research_notes": "Identical repeated output"}

        cb_static = CircuitBreaker(similarity_window=1, detection_mode="exact_match")
        w_static = cb_static.watch(static_node, name="researcher")
        w_static({})
        res_static = w_static({})
        assert res_static.get("circuit_breaker_triggered") is True

    def test_disable_half_open_ablation(self):
        """When enable_half_open=False, threshold >= half_open opens immediately."""
        fsm_two_stage = CircuitBreakerStateMachine(
            half_open_threshold=0.85,
            open_threshold=0.95,
            enable_half_open=True,
        )
        assert fsm_two_stage.update(0.88) == BreakerState.HALF_OPEN

        fsm_one_stage = CircuitBreakerStateMachine(
            half_open_threshold=0.85,
            open_threshold=0.95,
            enable_half_open=False,
        )
        assert fsm_one_stage.update(0.88) == BreakerState.OPEN


class _AsyncTestState(TypedDict):
    query: str
    research_notes: str
    iteration: int
    circuit_breaker_triggered: bool
    circuit_breaker_source: str | None
    final_output: str


class _ConcurrentTestState(TypedDict):
    mode: str
    output: str
    step: int
    circuit_breaker_triggered: bool


class TestAsyncAndConcurrencyIntegration:
    @pytest.mark.asyncio
    async def test_async_watch_and_wrap_with_ainvoke(self):
        """Async nodes wrapped via cb.watch() or cb.wrap() trigger properly under ainvoke."""
        import asyncio
        import inspect

        def deterministic_embed(text: str) -> list[float]:
            if "stuck" in text:
                return [1.0, 0.0]
            return [0.0, 1.0]

        async def async_researcher(state: _AsyncTestState) -> dict:
            await asyncio.sleep(0)
            return {
                "research_notes": "stuck same passage repeatedly",
                "iteration": state["iteration"] + 1,
            }

        async def async_writer(state: _AsyncTestState) -> dict:
            await asyncio.sleep(0)
            return {"final_output": f"handled:{state.get('circuit_breaker_source')}"}

        def route_researcher(state: _AsyncTestState) -> str:
            if state.get("circuit_breaker_triggered") or state["iteration"] >= 6:
                return "writer"
            return "researcher"

        cb = CircuitBreaker(
            similarity_window=1,
            embed_fn=deterministic_embed,
            watch_nodes=["researcher"],
            on_open="flag",
        )
        assert inspect.iscoroutinefunction(cb.watch(async_researcher, name="researcher"))

        wf = StateGraph(_AsyncTestState)
        wf.add_node("researcher", async_researcher)
        wf.add_node("writer", async_writer)
        wf.add_edge(START, "researcher")
        wf.add_conditional_edges("researcher", route_researcher)
        wf.add_edge("writer", END)
        compiled = cb.wrap(wf.compile())

        result = await compiled.ainvoke(
            {
                "query": "test async",
                "research_notes": "",
                "iteration": 0,
                "circuit_breaker_triggered": False,
                "circuit_breaker_source": None,
                "final_output": "",
            }
        )

        assert result["circuit_breaker_triggered"] is True
        assert result["circuit_breaker_source"] == "researcher"
        assert result["final_output"] == "handled:researcher"
        report = cb.report()
        assert report.breaker_triggered is True
        assert report.triggered_by == "researcher"
        assert report.node_reports["researcher"].call_count == 2

    @pytest.mark.asyncio
    async def test_concurrent_sessions_isolate_telemetry(self):
        """Concurrent asyncio tasks sharing one wrapped graph do not bleed state."""
        import asyncio

        def embed_by_text(text: str) -> list[float]:
            if text.startswith("repeat"):
                return [1.0, 0.0]
            step_idx = len(text) % 4
            vec = [0.0, 0.0, 0.0, 0.0]
            vec[step_idx] = 1.0
            return vec

        async def worker_node(state: _ConcurrentTestState) -> dict:
            await asyncio.sleep(0.01)
            next_step = state["step"] + 1
            if state["mode"] == "loop":
                return {"output": "repeat same sentence", "step": next_step}
            return {"output": "x" * next_step, "step": next_step}

        def route(state: _ConcurrentTestState) -> str:
            if state.get("circuit_breaker_triggered") or state["step"] >= 3:
                return END
            return "worker"

        cb = CircuitBreaker(
            similarity_window=1,
            embed_fn=embed_by_text,
            watch_nodes=["worker"],
            on_open="flag",
        )
        wf = StateGraph(_ConcurrentTestState)
        wf.add_node("worker", cb.watch(worker_node, name="worker"))
        wf.add_edge(START, "worker")
        wf.add_conditional_edges("worker", route)
        graph = wf.compile()

        async def run_one(mode: str):
            async with cb.session() as session:
                res = await graph.ainvoke(
                    {
                        "mode": mode,
                        "output": "",
                        "step": 0,
                        "circuit_breaker_triggered": False,
                    }
                )
                return res, session.report()

        (res_loop, rep_loop), (res_ok, rep_ok) = await asyncio.gather(
            run_one("loop"),
            run_one("clean"),
        )

        assert res_loop["circuit_breaker_triggered"] is True
        assert rep_loop.breaker_triggered is True
        assert rep_loop.triggered_by == "worker"

        assert res_ok["circuit_breaker_triggered"] is False
        assert rep_ok.breaker_triggered is False
        assert rep_ok.node_reports["worker"].call_count == 3
