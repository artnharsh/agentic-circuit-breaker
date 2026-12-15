# agentic-circuit-breaker

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Lightweight middleware that detects and interrupts **semantic thrashing loops** in stateful LangGraph multi-agent pipelines with **per-node fault localization** and real-time step telemetry.

---

## How It Works

1. **Per-Node Extraction & Embedding:** Each watched node's output text is extracted (`text_extractor` or automatic state/AIMessage fallback) and embedded locally via `all-MiniLM-L6-v2` (or your custom `embed_fn`).
2. **Sliding Window Similarity ($N$ vs $N - W$):** Every watched agent maintains its **own independent FSM and embedding history**, preventing unrelated agents from polluting similarity scores and pinpointing which node looped (`report.triggered_by`).
3. **3-State FSM (`CLOSED` → `HALF_OPEN` → `OPEN`):**
   - `similarity < half_open_threshold` (`0.85`): **`CLOSED`** — normal novel reasoning.
   - `0.85 <= similarity < 0.95`: **`HALF_OPEN`** — early warning + optional secondary verification.
   - `similarity >= open_threshold` (`0.95`): **`OPEN`** — loop confirmed; fires `on_open` intervention.
4. **Intervention (`on_open`) & Streaming (`on_step`):** Supports `"flag"` (inject `circuit_breaker_triggered=True` + `circuit_breaker_source`), `"abort"` (raise `CircuitBreakerTripped`), `"observe"` (telemetry-only shadow mode), or custom callables, plus a real-time `on_step(StepEvent)` callback.

---

## Installation

```bash
# Direct install from GitHub
pip install "git+https://github.com/artnharsh/agentic-circuit-breaker.git#subdirectory=packages/agentic-circuit-breaker"

# Or editable install from local clone
pip install -e packages/agentic-circuit-breaker

# Once published to PyPI:
# pip install agentic-circuit-breaker
```

---

## Quickstart

### Option 1: Wrap a Compiled LangGraph Graph (`cb.wrap`)

```python
from langgraph.graph import START, END, StateGraph
from agentic_circuit_breaker import CircuitBreaker

workflow = StateGraph(MyState)
workflow.add_node("researcher", researcher_node)
workflow.add_node("critic", critic_node)
workflow.add_node("writer", writer_node)
# ... edges ...
graph = workflow.compile()

cb = CircuitBreaker(
    half_open_threshold=0.85,
    open_threshold=0.95,
    similarity_window=2,
    watch_nodes=["researcher", "critic"],  # None = watch all nodes
    on_open="flag",
    on_step=lambda ev: print(ev.node_name, ev.similarity, ev.breaker_state),
)
protected_graph = cb.wrap(graph)

result = protected_graph.invoke({"query": "Your query"})
report = cb.report()
print(report.summary())
```

### Option 2: Watch Selected Nodes (`cb.watch`) + Route on Trip

```python
def after_critic(state: MyState) -> str:
    if state.get("circuit_breaker_triggered"):
        return "writer"
    return "writer" if state.get("done") else "researcher"


cb = CircuitBreaker()
workflow = StateGraph(MyState)
workflow.add_node("researcher", cb.watch(researcher_node, name="researcher"))
workflow.add_node("critic", cb.watch(critic_node, name="critic"))
workflow.add_node("writer", writer_node)
workflow.add_conditional_edges("critic", after_critic)
graph = workflow.compile()
```

Reuse a single `CircuitBreaker` instance safely across sequential runs with `cb.reset()`, or run concurrent FastAPI / async requests safely against a shared compiled graph using `cb.session()`:

### Option 3: Async Nodes & Concurrent Sessions (`ainvoke` + `cb.session`)

```python
cb = CircuitBreaker(half_open_threshold=0.85, open_threshold=0.95)


async def researcher_node(state: MyState) -> dict: ...


workflow = StateGraph(MyState)
workflow.add_node("researcher", cb.watch(researcher_node, name="researcher"))
# ... or call cb.wrap(graph) on any sync/async compiled graph ...
protected_graph = workflow.compile()

# Isolated per-request state across concurrent asyncio tasks
async with cb.session() as session:
    result = await protected_graph.ainvoke({"query": "Your query"})
    report = session.report()
```

---

## Configuration Reference

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `half_open_threshold` | `float` | `0.85` | Cosine similarity threshold for `HALF_OPEN` warning state. |
| `open_threshold` | `float` | `0.95` | Cosine similarity threshold for `OPEN` breaker trip. |
| `similarity_window` | `int` | `2` | Steps back to compare against ($N$ vs $N - W$). |
| `embedding_model` | `str` | `"all-MiniLM-L6-v2"` | SentenceTransformer model name for local CPU embeddings. |
| `embed_fn` | `Callable` | `None` | Optional custom embedding callback `(str) -> list[float]`. |
| `on_open` | `str \| Callable` | `"flag"` | `"flag"`, `"abort"`, `"observe"`, or `(state, result, node_name) -> dict`. |
| `watch_nodes` | `list[str] \| None` | `None` | Node allowlist (`None` = monitor all wrapped nodes). |
| `text_extractor` | `Callable` | `None` | Custom extractor `(node_name, result, state) -> str`. |
| `detection_mode` | `str` | `"semantic"` | `"semantic"` (cosine embeddings) or `"exact_match"` (string cache). |
| `enable_half_open` | `bool` | `True` | Disable for 1-stage threshold ablation testing. |
| `max_iterations` | `int \| None` | `None` | Optional hard step limit per watched node. |
| `on_step` | `Callable[[StepEvent], None]` | `None` | Real-time telemetry hook called after each watched step. |

---

## License

MIT License.
