# agentic-circuit-breaker

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Lightweight middleware that detects and interrupts **semantic thrashing loops** in stateful LangGraph multi-agent pipelines, pinpoints the exact looping node, and tracks real-time token telemetry.

---

## Installation

*(Recommended inside a project virtual environment.)*

```bash
# Install from GitHub
pip install "git+https://github.com/artnharsh/agentic-circuit-breaker.git#subdirectory=packages/agentic-circuit-breaker"

# Or preview build from TestPyPI
pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ agentic-circuit-breaker

# Or editable from source
pip install -e packages/agentic-circuit-breaker
```

---

## Quickstart

### 1. Wrap a Compiled Graph (`cb.wrap`)

```python
from langgraph.graph import END, START, StateGraph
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
    watch_nodes=["researcher", "critic"],
    on_open="flag",
    on_step=lambda ev: print(ev.node_name, ev.similarity, ev.breaker_state),
)
protected_graph = cb.wrap(graph)

result = protected_graph.invoke({"query": "Your query"})
print(cb.report().summary())
```

### 2. Wrap Selected Nodes + Safe Routing (`cb.watch`)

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

### 3. Async Nodes & Concurrent Requests (`cb.session`)

```python
cb = CircuitBreaker(half_open_threshold=0.85, open_threshold=0.95)


async def researcher_node(state: MyState) -> dict: ...


workflow = StateGraph(MyState)
workflow.add_node("researcher", cb.watch(researcher_node, name="researcher"))
protected_graph = workflow.compile()

# Isolated per-request telemetry across concurrent asyncio tasks
async with cb.session() as session:
    result = await protected_graph.ainvoke({"query": "Your query"})
    report = session.report()
```

---

## Configuration Reference

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `half_open_threshold` | `float` | `0.85` | Cosine similarity threshold for `HALF_OPEN` warning. |
| `open_threshold` | `float` | `0.95` | Cosine similarity threshold for `OPEN` interruption. |
| `similarity_window` | `int` | `2` | Steps back to compare against ($N$ vs $N - W$). |
| `embedding_model` | `str` | `"all-MiniLM-L6-v2"` | SentenceTransformer model name for local CPU embeddings. |
| `embed_fn` | `Callable` | `None` | Custom `(str) -> list[float]` embedding callback. |
| `on_open` | `str \| Callable` | `"flag"` | `"flag"`, `"abort"`, `"observe"`, or `(state, result, node_name) -> dict`. |
| `watch_nodes` | `list[str] \| None` | `None` | Node allowlist (`None` = monitor all wrapped nodes). |
| `text_extractor` | `Callable` | `None` | Custom extractor `(node_name, result, state) -> str`. |
| `detection_mode` | `str` | `"semantic"` | `"semantic"` (cosine FSM) or `"exact_match"` baseline. |
| `enable_half_open` | `bool` | `True` | Disable for 1-stage threshold ablation testing. |
| `max_iterations` | `int \| None` | `None` | Optional hard ceiling per watched node. |
| `on_step` | `Callable[[StepEvent], None]` | `None` | Real-time telemetry callback after each watched step. |

---

## License

MIT License.
