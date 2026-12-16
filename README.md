# Agentic Circuit Breaker

[![PyPI version](https://img.shields.io/pypi/v/agentic-circuit-breaker.svg)](https://pypi.org/project/agentic-circuit-breaker/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-orange.svg)](https://github.com/langchain-ai/langgraph)
[![React 19 + Vite](https://img.shields.io/badge/dashboard-React%2019%20+%20Vite-61dafb.svg)](apps/dashboard)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Real-time middleware that detects and interrupts **semantic thrashing loops** in stateful LangGraph multi-agent pipelines, paired with a FastAPI/SQLite telemetry engine and a live React Bento observability dashboard.

> **How it works, architecture diagrams, API specs, and Gemini benchmark results:** see [**docs/HOW_IT_WORKS.md**](docs/HOW_IT_WORKS.md).

---

## 1. Use as a Python Library (in any LangGraph app)

### Install

*(Always install inside a virtual environment so OS Python stays untouched.)*

```bash
python -m venv .venv && source .venv/bin/activate

# Install from PyPI
pip install agentic-circuit-breaker

# Or install directly from GitHub / local source
# pip install "git+https://github.com/artnharsh/agentic-circuit-breaker.git#subdirectory=packages/agentic-circuit-breaker"
# pip install -e packages/agentic-circuit-breaker
```

### Quickstart

```python
from agentic_circuit_breaker import CircuitBreaker

cb = CircuitBreaker(
    half_open_threshold=0.85,  # Warning state
    open_threshold=0.95,       # Trips breaker & stops loop
    similarity_window=2,       # Compares turn N vs turn N-2
    on_open="flag",            # "flag" | "abort" | "observe"
)

# Option A: Wrap an entire compiled LangGraph graph (sync or async)
protected_graph = cb.wrap(graph)
result = protected_graph.invoke({"query": "Your prompt"})

# Option B: Wrap specific nodes
workflow.add_node("researcher", cb.watch(researcher_node))

# Concurrent async safety (e.g. FastAPI servers)
async with cb.session() as session:
    result = await protected_graph.ainvoke({"query": "Your prompt"})
    report = session.report()
```

In your conditional edge, route on `state.get("circuit_breaker_triggered")` to jump straight to partial summarization instead of crashing with `GraphRecursionError`. See [packages/agentic-circuit-breaker/README.md](packages/agentic-circuit-breaker/README.md) for more library examples.

---

## 2. Run the Full Platform (Engine + Dashboard)

### Prerequisites
- Python **3.11+** (`uv` recommended)
- Node.js **18+** & `npm`

### Setup & Launch

```bash
git clone https://github.com/artnharsh/agentic-circuit-breaker.git
cd agentic-circuit-breaker

make install            # Creates .env from .env.example and installs Python workspace
make dashboard-install  # Installs React dashboard dependencies
```

Configure `.env` (see [`.env.example`](.env.example)):
- Use `LLM_PROVIDER=mock` for free offline testing, or set `LLM_PROVIDER=gemini` (+ `GEMINI_API_KEY` and `ENABLE_WEB_TOOLS=true`) for live Gemini & Web search runs (`groq`, `openai`, and `anthropic` are also supported).

Start the backend engine and React dashboard in two terminals:

```bash
# Terminal 1 — FastAPI Engine + SSE Telemetry (http://localhost:8000/docs)
make dev

# Terminal 2 — React Frosted-Glass Bento Dashboard (http://localhost:5173)
make dashboard-dev
```

---

## 3. Repository Map

| Path | Purpose |
| :--- | :--- |
| [`packages/agentic-circuit-breaker`](packages/agentic-circuit-breaker) | Standalone `agentic-circuit-breaker` library (`CircuitBreaker`, `BreakerSession`, FSM, tests). |
| [`apps/engine`](apps/engine) | FastAPI + SQLite telemetry service and 5-agent LangGraph RAG/Web pipeline. |
| [`apps/dashboard`](apps/dashboard) | React 19 + Vite + Tailwind CSS frosted-glass Bento UI with real-time Loop Guard Dial & SSE trace viewer. |
| [`scripts`](scripts) | CLI comparison runner (`run_query.py`), benchmark suites, and statistical report generators. |
| [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md) | Architecture, FSM internals, full configuration reference, REST/SSE endpoints, and publishing guide. |

---

## 4. Tests & Verification

```bash
LLM_PROVIDER=mock .venv/bin/pytest -q          # Run Python library & engine test suite
make lint                                      # Run ruff lint + format checks
npm --prefix apps/dashboard run typecheck      # Typecheck dashboard
npm --prefix apps/dashboard run build          # Production frontend bundle
```

---

## License & Contributors

MIT License — see [LICENSE](LICENSE).  
**PCCOE B.Tech Research Project (2026–27):** Harshal Patil, Piyush Patil, Sayali Pawar, Shreya Mahadik · Supervised by Prof. Sonika Gill.
