# How Agentic Circuit Breaker Works

Deep dive into the detection mechanics, LangGraph integration internals, API endpoints, live benchmark evidence, and release workflow.

For quick setup and installation, see the [main README](../README.md).

---

## 1. The Failure Mode: Semantic Thrashing

In stateful multi-agent RAG or tool-calling workflows (`Planner -> Researcher -> Analyst -> Critic -> Writer`), unanswerable queries or missing evidence often trap the pipeline in a **semantic thrashing loop**:

```
               ┌───────────────┐
  START ──────►│    Planner    │◄──────────────────────────────────────┐
               └───────┬───────┘                                       │
                       ▼                                               │
               ┌───────────────┐                                       │
               │  Researcher   │  (Local RAG or DuckDuckGo/Wiki/arXiv) │
               └───────┬───────┘                                       │
                       ▼                                               │
               ┌───────────────┐                                       │
               │    Analyst    │                                       │ RETRY
               └───────┬───────┘                                       │ (no new progress)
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

- **Without Circuit Breaker (Baseline):** Agents repeatedly rephrase the same search angle and critique until LangGraph exhausts `recursion_limit`, throwing `GraphRecursionError`, returning no answer, and wasting tokens.
- **With Circuit Breaker (`on_open="flag"`):** The middleware detects near-identical semantic output loops early, sets `circuit_breaker_triggered=True` with `circuit_breaker_source="<node>"`, and redirects the graph directly to `Writer` for graceful partial synthesis.

---

## 2. Internal Detection Pipeline

Inside [`packages/agentic-circuit-breaker`](../packages/agentic-circuit-breaker):

1. **Text Extraction (`text_extractor`):** After each watched node executes, output text is extracted from common state fields (`research_notes`, `plan`, `analysis`, `critique`, `output`, `content`) or the latest LangChain `AIMessage`.
2. **Local Embeddings (`EmbeddingService`):** Extracts a 384-dimensional CPU vector via `all-MiniLM-L6-v2` (cached locally after initial download) or calls any custom `embed_fn(text) -> list[float]`.
3. **Sliding-Window Cosine Similarity ($N$ vs $N - W$):** Every watched node maintains its **own independent history buffer and Finite State Machine (FSM)**. Comparing turn $N$ against turn $N - W$ (`similarity_window=2` by default) accommodates alternating multi-agent passes without polluting one agent's signal with another's.
4. **3-State Finite State Machine (`CircuitBreakerStateMachine`):**
   - **`CLOSED`** (`similarity < half_open_threshold`, default `0.85`): Healthy, novel exploration.
   - **`HALF_OPEN`** (`0.85 <= similarity < 0.95`): Early warning state; runs secondary convergence check via `HalfOpenVerifier`.
   - **`OPEN`** (`similarity >= open_threshold`, default `0.95`): Thrashing confirmed — triggers `on_open` intervention and records the exact culprit node.
5. **Intervention Strategies (`on_open`):**
   - `"flag"` *(default)*: Injects `circuit_breaker_triggered=True` and `circuit_breaker_source` into state so conditional edges jump to partial summarization.
   - `"abort"`: Immediately raises `CircuitBreakerTripped`.
   - `"observe"`: Shadow mode — logs similarity scores, FSM states, and tokens without interrupting (used for baseline benchmarking).
   - Custom callable `(state, result, node_name) -> dict`.
6. **Real-Time Telemetry (`on_step`):** Emits a `StepEvent` (`node_name`, `call_count`, `similarity`, `breaker_state`, `token_usage`, `input_text`, `output_text`) after every watched turn, powering live Server-Sent Events (SSE) and SQLite trace storage.

---

## 3. Sync, Async, and Concurrent Request Isolation

- **Both Sync & Async Nodes:** `cb.watch(fn)` inspects `fn` and returns an `async def` or sync wrapper using `@functools.wraps(fn)`, preserving function signatures (`RunnableConfig` / `runtime`) and coroutine semantics (`inspect.iscoroutinefunction`). `cb.wrap(graph)` wraps **both** `.func` and `.afunc` on LangGraph `RunnableCallable` nodes so `await graph.ainvoke(...)` never bypasses monitoring.
- **Concurrent Requests (`cb.session()`):** Sharing one pre-compiled graph across concurrent API requests is safe via Python `ContextVar` isolation (`with cb.session() as session:` or `async with cb.session() as session:`). Every concurrent run receives isolated trackers, similarity history, and `session.report()` without reloading embeddings.

---

## 4. Configuration Reference (`CircuitBreaker` / `BreakerConfig`)

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `half_open_threshold` | `float` | `0.85` | Cosine similarity threshold entering `HALF_OPEN`. |
| `open_threshold` | `float` | `0.95` | Cosine similarity threshold tripping `OPEN`. |
| `similarity_window` | `int` | `2` | Steps back to compare against ($N$ vs $N - W$). |
| `embedding_model` | `str` | `"all-MiniLM-L6-v2"` | Local SentenceTransformer model name. |
| `embed_fn` | `Callable` | `None` | Custom `(str) -> list[float]` embedding callback. |
| `on_open` | `str \| Callable` | `"flag"` | `"flag"`, `"abort"`, `"observe"`, or custom handler. |
| `watch_nodes` | `list[str] \| None` | `None` | Explicit node allowlist (`None` watches all wrapped nodes). |
| `text_extractor` | `Callable` | `None` | Custom `(node_name, result, state) -> str`. |
| `detection_mode` | `str` | `"semantic"` | `"semantic"` (cosine FSM) or `"exact_match"` baseline. |
| `enable_half_open` | `bool` | `True` | Set `False` for 1-stage threshold ablation testing. |
| `max_iterations` | `int \| None` | `None` | Optional hard ceiling per watched node. |
| `on_step` | `Callable[[StepEvent], None]` | `None` | Real-time telemetry callback invoked per watched step. |

---

## 5. Live Evidence (`gemini-3.5-flash-lite`)

Observed on an unanswerable real-time web query (`Verify and list the exact 2024 Scope 1, Scope 2, and Scope 3 CO2 emissions...`) with `ENABLE_WEB_TOOLS=true`, `RECURSION_LIMIT=24`, `SIMILARITY_HALF_OPEN=0.85`, `SIMILARITY_OPEN=0.95` (full trace in [`data/live_gemini_comparison_output.txt`](../data/live_gemini_comparison_output.txt)):

| Metric | Baseline (No Breaker) | Protected (Circuit Breaker) | Outcome / Delta |
| :--- | :--- | :--- | :--- |
| **Status** | `crashed` (`GraphRecursionError`) | `breaker_triggered` | **Graceful partial synthesis** |
| **Culprit Isolated** | None (`RecursionLimit`) | **`planner`** (`sim=0.9631`) | **Exact node attribution** |
| **Steps Executed** | 24 steps | 14 steps (3 cycles) | **10 steps eliminated** |
| **Billed Tokens** | 40,603 tokens | 20,567 tokens | **20,036 saved (-49.4%)** |
| **Latency** | 239.6s | 132.9s | **106.8s saved** |

---

## 6. FastAPI Engine Endpoints & CLI Tools

| Endpoint | Description |
| :--- | :--- |
| `GET /health` | Liveness check + active LLM provider/model and `.env` thresholds. |
| `POST /runs` | Execute pipeline synchronously and persist trace to SQLite. |
| `POST /runs/stream` | Stream real-time SSE (`run_started`, `node_started`, `step`, `run_completed`). |
| `POST /runs/compare` | Side-by-side Baseline vs. Protected (and optional Exact-Match) run. |
| `GET /runs` | Paginated SQLite run history (`limit`, `offset`, `status`). |
| `GET /runs/stats` | Aggregate metrics across all SQLite runs + culprit distribution. |
| `GET /runs/{run_id}` | Full trace, per-node summary, and ordered step timeline. |
| `GET /benchmarks/samples` | Evaluation queries loaded from `data/benchmarks/` & `data/adversarial_queries/`. |
| `GET /corpus`, `POST /corpus` | Inspect or add documents into the local semantic RAG index. |

### Experiment & Benchmark Scripts

```bash
# Single query comparison
uv run python scripts/run_query.py --compare --research-mode web --query "Your query"

# Makefile quick demos
make demo-crash
make demo-protected
make demo-normal

# Batch evaluation & ablation scripts
uv run python scripts/run_experiment.py --queries data/adversarial_queries/thrashing.jsonl
uv run python scripts/run_ablation.py
uv run python scripts/generate_report.py
```

---

## 7. Releasing New Versions to PyPI

Automated CI release lives in [`.github/workflows/publish-library.yml`](../.github/workflows/publish-library.yml) (using PyPI Trusted Publishing):

```bash
# Build distributions locally into dist/agentic-circuit-breaker/
make build-lib

# Tag and push a release to publish automatically via GitHub Actions
git tag v0.1.0 && git push origin v0.1.0

# Or upload manually with a PyPI token
uv publish dist/agentic-circuit-breaker/* --token "$PYPI_TOKEN"
```
