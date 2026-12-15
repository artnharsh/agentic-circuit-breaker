# Agentic Circuit Breaker

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-orange.svg)](https://github.com/langchain-ai/langgraph)
[![React 19 + Vite](https://img.shields.io/badge/dashboard-React%2019%20+%20Vite-61dafb.svg)](./apps/dashboard)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

A real-time middleware that detects and interrupts **semantic thrashing loops** in stateful LangGraph multi-agent pipelines, complete with **per-node fault localization**, a **FastAPI/SQLite observability engine**, and a **frosted-glass Bento dashboard**.

Instead of burning API tokens until `recursion_limit` kills a stuck graph with `GraphRecursionError`, `agentic-circuit-breaker` embeds node outputs locally, monitors each agent's trajectory through an independent Finite State Machine (`CLOSED` -> `HALF_OPEN` -> `OPEN`), pinpoints the looping agent, and reroutes execution to synthesize a graceful partial answer.

---

## How It Works

### 1. The Failure Mode: Semantic Thrashing
In stateful multi-agent RAG or tool-using graphs (for example, `Planner -> Researcher -> Analyst -> Critic`), an unanswerable query, ambiguous web result, or missing corpus fact can trap the pipeline in a **semantic thrashing loop**:

```
               ┌───────────────┐
  START ──────►│    Planner    │◄──────────────────────────────────────┐
               └───────┬───────┘                                       │
                       ▼                                               │
               ┌───────────────┐                                       │
               │  Researcher   │  (RAG corpus or Web search/tools)     │
               └───────┬───────┘                                       │
                       ▼                                               │
               ┌───────────────┐                                       │ RETRY
               │    Analyst    │                                       │ (no new progress)
               └───────┬───────┘                                       │
                       ▼                                               │
               ┌───────────────┐                                       │
               │    Critic     ├───────────────────────────────────────┘
               └───────┬───────┘
                       │ SATISFIED  (or OPEN breaker shortcut)
                       ▼
               ┌───────────────┐
               │    Writer     ├───► END (Verified answer OR graceful recovery)
               └───────────────┘
```

- **Baseline (Unprotected):** Agents keep retrying slightly reworded queries or repeating conclusions until LangGraph hits `recursion_limit` and crashes (`GraphRecursionError`), returning no answer and wasting prompt/completion tokens.
- **With Circuit Breaker (`on_open="flag"`):** The middleware intercepts watched nodes transparently, catches semantic convergence before wasted cycles compound, marks `circuit_breaker_triggered=True` with `circuit_breaker_source="<node>"`, and redirects the graph to `Writer` for graceful partial summarization.

### 2. Core Detection Mechanism
Inside [`packages/agentic-circuit-breaker`](file:///home/xcaliber/Projects/agentic-circuit-breaker/packages/agentic-circuit-breaker):

1. **Text Extraction & Local Embeddings:** After each watched node runs, its text output is extracted (`text_extractor` or automatic state/message extraction) and embedded locally via `all-MiniLM-L6-v2` (384-dim CPU vector, cached locally) or any custom `embed_fn`.
2. **Sliding Window Cosine Comparison ($N$ vs $N - W$):** Each watched node owns an **independent history buffer and FSM**. Comparing turn $N$ to turn $N - W$ (`similarity_window=2` by default) accommodates alternating multi-agent cycles without conflating one node's output with another's.
3. **3-State Finite State Machine:**
   - **`CLOSED`** (`similarity < half_open_threshold`, default `0.85`): Agent is making novel progress.
   - **`HALF_OPEN`** (`0.85 <= similarity < 0.95`): Early warning state; optionally verified via secondary signals before tripping.
   - **`OPEN`** (`similarity >= open_threshold`, default `0.95`): Loop confirmed — intervention triggers immediately and identifies the culprit node.
4. **Intervention Modes (`on_open`):**
   - `"flag"` *(default)*: Injects `circuit_breaker_triggered=True` and `circuit_breaker_source` into the returned state dict so your conditional edge can jump safely to a synthesis/fallback node.
   - `"abort"`: Immediately raises `CircuitBreakerTripped`.
   - `"observe"`: Shadow mode — computes similarities, states, and token counts without halting (used to benchmark Baseline runs cleanly).
   - Callable `(state, result, node_name) -> dict`: Custom remediation handler.
5. **Streaming Hook (`on_step`):** Emits a `StepEvent` (`node_name`, `call_count`, `similarity`, `breaker_state`, `token_usage`, `input_text`, `output_text`) after every node transition, powering live Server-Sent Events (SSE) and database logging.

---

## Live Evidence (Gemini 3.5 Flash-Lite Comparison)

Verified against a real multi-agent web-search query (`Verify and list the exact 2024 Scope 1, Scope 2, and Scope 3 CO2 emissions...`) with `ENABLE_WEB_TOOLS=true`, `RECURSION_LIMIT=24`, `SIMILARITY_HALF_OPEN=0.85`, `SIMILARITY_OPEN=0.95` (full trace saved in [`data/live_gemini_comparison_output.txt`](file:///home/xcaliber/Projects/agentic-circuit-breaker/data/live_gemini_comparison_output.txt)):

| Metric | Baseline (No Breaker) | Protected (Circuit Breaker) | Savings / Outcome |
| :--- | :--- | :--- | :--- |
| **Final Status** | `crashed` (`GraphRecursionError`) | `breaker_triggered` | **Graceful partial synthesis returned** |
| **Culprit Isolated** | None (`RecursionLimit`) | **`planner`** (`sim=0.9631`) | **100% node attribution** |
| **Graph Steps Executed** | 24 steps | 14 steps (3 cycles) | **10 steps eliminated** |
| **Total Billed Tokens** | 40,603 tokens | 20,567 tokens | **20,036 tokens saved (-49.4%)** |
| **End-to-End Latency** | 239.6s | 132.9s | **106.8s saved** |

---

## Using `agentic-circuit-breaker` in Your Own LangGraph App

### Option 1: Install the Library

```bash
# Install directly from GitHub
pip install "git+https://github.com/artnharsh/agentic-circuit-breaker.git#subdirectory=packages/agentic-circuit-breaker"

# Or editable install from a cloned repository
pip install -e packages/agentic-circuit-breaker

# Once published to PyPI:
# pip install agentic-circuit-breaker
```

### Option 2: Wrap Any Compiled Graph (`cb.wrap`)

```python
from langgraph.graph import START, END, StateGraph
from agentic_circuit_breaker import CircuitBreaker

# 1. Build and compile your existing LangGraph workflow
workflow = StateGraph(MyAgentState)
workflow.add_node("researcher", researcher_node)
workflow.add_node("critic", critic_node)
workflow.add_node("writer", writer_node)
# ... edges & conditional routing ...
graph = workflow.compile()

# 2. Wrap the graph in one call
cb = CircuitBreaker(
    half_open_threshold=0.85,
    open_threshold=0.95,
    similarity_window=2,
    watch_nodes=["researcher", "critic"],  # None watches every node
    on_open="flag",                        # "flag" | "abort" | "observe" | custom fn
    on_step=lambda ev: print(f"[{ev.node_name}] sim={ev.similarity} state={ev.breaker_state}"),
)
protected_graph = cb.wrap(graph)

# 3. Invoke normally
result = protected_graph.invoke({"query": "Your multi-hop research prompt"})

# 4. Inspect diagnostics
report = cb.report()
print(report.summary())
if report.breaker_triggered:
    print(f"Stopped looping node '{report.triggered_by}' at step {report.trigger_iteration}")

# Reuse across requests
cb.reset()
```

### Option 3: Wrap Individual Nodes + Graceful Routing (`cb.watch`)

When using `on_open="flag"`, check `state.get("circuit_breaker_triggered")` inside your conditional edges to jump cleanly to your synthesis node instead of retrying:

```python
def route_after_critic(state: MyAgentState) -> str:
    if state.get("circuit_breaker_triggered"):
        return "writer"  # force partial summary immediately
    return "writer" if state.get("satisfied") else "researcher"

cb = CircuitBreaker(half_open_threshold=0.85, open_threshold=0.95)

workflow = StateGraph(MyAgentState)
workflow.add_node("researcher", cb.watch(researcher_node, name="researcher"))
workflow.add_node("critic", cb.watch(critic_node, name="critic"))
workflow.add_node("writer", writer_node)  # terminal synthesis node (unwatched)
workflow.add_conditional_edges("critic", route_after_critic)
graph = workflow.compile()
```

---

## Configuration Reference (`CircuitBreaker` / `BreakerConfig`)

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `half_open_threshold` | `float` | `0.85` | Cosine similarity $\ge$ threshold transitions node FSM to `HALF_OPEN`. |
| `open_threshold` | `float` | `0.95` | Cosine similarity $\ge$ threshold triggers `OPEN` intervention. |
| `similarity_window` | `int` | `2` | Lookback offset comparing step $N$ against step $N - W$. |
| `embedding_model` | `str` | `"all-MiniLM-L6-v2"` | Local SentenceTransformer model name (CPU inference). |
| `embed_fn` | `Callable` | `None` | Optional custom embedding callback `(str) -> list[float]`. |
| `on_open` | `str \| Callable` | `"flag"` | `"flag"`, `"abort"`, `"observe"`, or `(state, result, node_name) -> dict`. |
| `watch_nodes` | `list[str] \| None` | `None` | Node allowlist to track (`None` watches all wrapped nodes). |
| `text_extractor` | `Callable` | `None` | Custom extractor `(node_name, result, state) -> str`. |
| `detection_mode` | `str` | `"semantic"` | `"semantic"` (cosine FSM) or `"exact_match"` (normalized string baseline). |
| `enable_half_open` | `bool` | `True` | Set `False` to test 1-stage threshold ablation without `HALF_OPEN`. |
| `max_iterations` | `int \| None` | `None` | Optional hard ceiling per watched node regardless of similarity. |
| `on_step` | `Callable[[StepEvent], None]` | `None` | Real-time telemetry callback invoked after every watched node execution. |

---

## Running the Full Stack (Engine + React Bento Dashboard)

### Prerequisites
- Python **3.11+** (`uv` recommended)
- Node.js **18+** & `npm` (for the React dashboard)

### 1. Configure Environment & Install Dependencies
```bash
git clone https://github.com/artnharsh/agentic-circuit-breaker.git
cd agentic-circuit-breaker

make install
make dashboard-install
```

Edit `.env` (copied from [`.env.example`](file:///home/xcaliber/Projects/agentic-circuit-breaker/.env.example)) to select an LLM provider:
- `LLM_PROVIDER=mock` — zero-cost deterministic mock mode for local tests & development.
- `LLM_PROVIDER=gemini` (+ `GEMINI_API_KEY`) — live Google Gemini (`gemini-3.5-flash-lite`), optionally with `ENABLE_WEB_TOOLS=true` for real DuckDuckGo/Wikipedia/arXiv research.
- `groq`, `openai` (or Ollama via `OPENAI_BASE_URL`), and `anthropic` are also supported in [`apps/engine/src/engine/llm/client.py`](file:///home/xcaliber/Projects/agentic-circuit-breaker/apps/engine/src/engine/llm/client.py).

### 2. Start the Engine Backend & Dashboard UI
Run each command in a separate terminal:

```bash
# Terminal 1 — FastAPI Engine + SQLite + SSE telemetry (http://localhost:8000)
make dev

# Terminal 2 — React Frosted-Glass Bento Dashboard (http://localhost:5173)
make dashboard-dev
```

Swagger API documentation is available at `http://localhost:8000/docs`.

### Dashboard Capabilities (`apps/dashboard`)
- **Overview:** Floating Bento command console with an interactive **Loop Guard Dial** (live peak cosine similarity + `HALF_OPEN`/`OPEN` threshold markers + `-`/`+` steppers), live **2×2 active agent tiles** (`Planner`, `Researcher`, `Analyst`, `Critic`), live stopwatch + event bar, similarity sparkline, and recent trace switcher.
- **Traces:** Searchable/filterable SQLite trace history, per-step similarity curve, full output/crash diagnostics, and expandable per-node input/output snapshots streamed live over SSE (`run_started`, `node_started`, `step`, `run_completed`).
- **Compare:** Side-by-side live comparison streaming (`Baseline` vs `Exact-Match` vs `Circuit Breaker`), token savings bar chart, threshold/ablation controls, and SQLite culprit node distribution.
- **Datasets:** Live loader over [`data/benchmarks/musique_eval.jsonl`](file:///home/xcaliber/Projects/agentic-circuit-breaker/data/benchmarks/musique_eval.jsonl) (40 balanced MuSiQue multi-hop queries with isolated `context_docs`) and [`data/adversarial_queries/`](file:///home/xcaliber/Projects/agentic-circuit-breaker/data/adversarial_queries), plus local RAG corpus upload/indexing.

### 3. CLI & Experiment Scripts

```bash
# Side-by-side single query demo (in-process or against running server)
uv run python scripts/run_query.py --compare --research-mode web --query "Your query here"

# Makefile shortcuts
make demo-crash      # Baseline adversarial run (reproduces GraphRecursionError)
make demo-protected  # Protected adversarial run (trips breaker & summarizes gracefully)
make demo-normal     # Standard query (completes cleanly in CLOSED state)

# Batch benchmark & 2x2 ablation runners
uv run python scripts/run_experiment.py --queries data/adversarial_queries/thrashing.jsonl
uv run python scripts/run_ablation.py
uv run python scripts/generate_report.py
```

---

## Engine REST & SSE API Summary

| Method & Path | Description |
| :--- | :--- |
| `GET /health` | Liveness check returning active LLM provider/model and `.env` thresholds (`config`). |
| `POST /runs` | Execute a multi-agent run synchronously and persist full trace to SQLite. |
| `POST /runs/stream` | Execute a run while streaming Server-Sent Events (`run_started`, `node_started`, `step`, `run_completed`). |
| `POST /runs/compare` | Run unprotected Baseline, optional Exact-Match, and Protected arms side-by-side. |
| `GET /runs` | List paginated run summaries ordered newest first (`limit`, `offset`, `status`). |
| `GET /runs/stats` | Aggregate SQLite statistics across all runs (totals, crash vs. trip token averages, culprit breakdown). |
| `GET /runs/{run_id}` | Fetch full run details, per-node summaries, and ordered step timeline. |
| `GET /benchmarks/samples` | Load evaluation queries and MuSiQue `context_docs` directly from `data/`. |
| `GET /corpus`, `POST /corpus` | Inspect or add markdown/text documents into the local semantic RAG index. |

---

## Repository Structure

```
agentic-circuit-breaker/
├── packages/
│   └── agentic-circuit-breaker/      # Standalone reusable library
│       ├── pyproject.toml
│       ├── README.md
│       ├── src/agentic_circuit_breaker/
│       │   ├── breaker.py            # CircuitBreaker (watch, wrap, report, reset)
│       │   ├── interceptor.py        # Per-node tracker & step wrapper
│       │   ├── state_machine.py      # CLOSED -> HALF_OPEN -> OPEN FSM
│       │   ├── verifier.py           # Secondary HALF_OPEN verifier
│       │   ├── similarity.py         # Cosine similarity utilities
│       │   ├── embeddings.py         # SentenceTransformer wrapper + local cache
│       │   ├── intervention.py       # Intervention strategies & exceptions
│       │   ├── types.py              # RunReport, NodeReport, StepEvent, TokenUsage
│       │   └── config.py             # BreakerConfig dataclass
│       └── tests/                    # Library unit & edge-case tests
├── apps/
│   ├── engine/                       # FastAPI service + 5-agent LangGraph RAG pipeline
│   │   ├── src/engine/
│   │   │   ├── agentic_graph/        # State, StateGraph, Planner/Researcher/Analyst/Critic/Writer
│   │   │   ├── api/                  # REST + SSE routes (/runs, /benchmarks, /corpus, /health)
│   │   │   ├── interceptor/          # Engine hooks, SQLite LogStore, token counter
│   │   │   ├── llm/                  # Gemini, Groq, OpenAI, Anthropic, Mock client & tokenizer
│   │   │   ├── rag/                  # Local semantic retriever + DuckDuckGo/Wiki/arXiv tools
│   │   │   └── storage/              # Async SQLite ORM models & migrations
│   │   └── tests/                    # FastAPI, SSE, RAG, and report tests
│   └── dashboard/                    # React 19 + Vite + Tailwind CSS frosted-glass Bento UI
├── scripts/                          # Benchmark runners, MuSiQue loader, demo & report scripts
├── data/                             # SQLite DB, RAG corpus, MuSiQue & adversarial JSONL datasets
├── docs/                             # Architecture notes & delivery plan
├── Makefile                          # Dev, test, lint, format, and demo targets
└── .env.example                      # Environment template
```

---

## Testing & Verification

```bash
# Run full Python unit & integration tests (uses LLM_PROVIDER=mock by default in test suite)
LLM_PROVIDER=mock .venv/bin/pytest -q

# Lint & check formatting
make lint

# Typecheck & production build for the React dashboard
npm --prefix apps/dashboard run typecheck
npm --prefix apps/dashboard run build
```

---

## Building & Publishing the Standalone Package

A GitHub Actions release workflow is configured at [`.github/workflows/publish-library.yml`](file:///home/xcaliber/Projects/agentic-circuit-breaker/.github/workflows/publish-library.yml) using PyPI Trusted Publishing (OIDC):

```bash
# Build wheel + source distribution locally into dist/agentic-circuit-breaker/
make build-lib

# Option A: Automated release via GitHub Actions (configure Trusted Publisher on pypi.org / test.pypi.org)
git tag v0.1.0 && git push origin v0.1.0

# Option B: Direct upload with a PyPI API token
uv publish dist/agentic-circuit-breaker/* --token "$PYPI_TOKEN"
```

---

## Academic Context

**B.Tech Research Project**  
Department of Computer Engineering, Pimpri Chinchwad College of Engineering (PCCOE), Pune  
*Academic Year 2026–27*

- **Supervisor:** Prof. Sonika Gill
- **Team Members:**
  - Harshal Patil
  - Piyush Patil
  - Sayali Pawar
  - Shreya Mahadik

---

## License

This project is licensed under the [MIT License](file:///home/xcaliber/Projects/agentic-circuit-breaker/LICENSE).
