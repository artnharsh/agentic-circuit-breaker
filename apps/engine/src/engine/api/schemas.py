"""Pydantic request/response schemas for the Engine API."""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class RunStatus(str, Enum):
    """Possible outcomes of a pipeline run."""

    COMPLETED = "completed"
    CRASHED = "crashed"
    BREAKER_TRIGGERED = "breaker_triggered"
    RUNNING = "running"


class RunRequest(BaseModel):
    """POST /runs and POST /runs/stream — request body."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The query to run through the multi-agent RAG pipeline.",
        examples=["What is solar energy and how does it work?"],
    )
    use_circuit_breaker: bool = Field(
        default=False,
        description=(
            "Enable active circuit breaker intervention. "
            "False = baseline (observes telemetry without interrupting). "
            "True = protected (trips OPEN on semantic thrashing)."
        ),
    )
    half_open_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional override for HALF_OPEN cosine similarity threshold.",
    )
    open_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional override for OPEN cosine similarity threshold.",
    )
    similarity_window: int | None = Field(
        default=None,
        ge=1,
        le=10,
        description="Optional override for N-vs-(N-W) comparison window.",
    )
    recursion_limit: int | None = Field(
        default=None,
        ge=4,
        le=100,
        description="Optional override for LangGraph recursion_limit.",
    )
    detection_mode: Literal["semantic", "exact_match"] = Field(
        default="semantic",
        description="Loop detector algorithm: 'semantic' (ours) or 'exact_match' (GPTCache-style baseline).",
    )
    enable_half_open: bool = Field(
        default=True,
        description="Use 2-stage HALF_OPEN warning before OPEN (set False for ablation runs).",
    )
    research_mode: Literal["auto", "rag", "web"] = Field(
        default="auto",
        description="'rag' (context docs only), 'web' (live web/arXiv/Wikipedia), or 'auto'.",
    )
    context_docs: list[str] | None = Field(
        default=None,
        description="Optional per-run context documents (overrides static data/corpus for benchmark/eval runs).",
    )


class IterationStepSchema(BaseModel):
    """Single node execution step in a run timeline."""

    step: int
    call_count: int | None = None
    node: str
    similarity: float | None = None
    breaker_state: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    input_text: str | None = None
    output_text: str | None = None
    timestamp: datetime


class NodeSummarySchema(BaseModel):
    """Per-node diagnostic breakdown for dashboard cards and charts."""

    node_name: str
    call_count: int
    final_state: str
    max_similarity: float
    is_thrashing: bool
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class RunResponse(BaseModel):
    """Full run response returned by POST /runs and GET /runs/{run_id}."""

    run_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    status: RunStatus
    query: str
    output: str | None = None
    error: str | None = None
    iterations: int = 0
    circuit_breaker_enabled: bool = False
    circuit_breaker_triggered: bool = False
    circuit_breaker_source: str | None = None
    trigger_iteration: int | None = None
    tokens_used: int | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    duration_ms: float | None = None
    llm_provider: str | None = None
    llm_model: str | None = None
    created_at: datetime | None = None
    node_reports: dict[str, NodeSummarySchema] = Field(default_factory=dict)
    timeline: list[IterationStepSchema] = Field(default_factory=list)


class RunSummaryItem(BaseModel):
    """Compact run metadata for GET /runs listing."""

    run_id: str
    query: str
    status: RunStatus
    iterations: int
    circuit_breaker_enabled: bool
    circuit_breaker_triggered: bool
    circuit_breaker_source: str | None = None
    tokens_used: int = 0
    duration_ms: float | None = None
    llm_provider: str | None = None
    llm_model: str | None = None
    created_at: datetime


class RunListResponse(BaseModel):
    """Paginated list of runs."""

    runs: list[RunSummaryItem]
    count: int


class CompareRequest(BaseModel):
    """POST /runs/compare — side-by-side baseline vs protected execution."""

    query: str = Field(..., min_length=1, max_length=2000)
    half_open_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    open_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    similarity_window: int | None = Field(default=None, ge=1, le=10)
    recursion_limit: int | None = Field(default=None, ge=4, le=100)
    research_mode: Literal["auto", "rag", "web"] = "auto"
    context_docs: list[str] | None = None
    include_exact_match: bool = Field(
        default=False,
        description="Also evaluate the exact_match baseline arm alongside baseline and protected.",
    )


class CompareResponse(BaseModel):
    """Side-by-side Baseline vs Circuit Breaker comparison."""

    query: str
    baseline: RunResponse
    exact_match: RunResponse | None = None
    protected: RunResponse
    tokens_saved: int
    tokens_saved_pct: float
    time_saved_ms: float


class CorpusDocumentItem(BaseModel):
    """Summary of one indexed corpus document."""

    source: str
    chunk_count: int
    sections: list[str]


class CorpusListResponse(BaseModel):
    """GET /corpus response."""

    documents: list[CorpusDocumentItem]
    total_documents: int
    total_chunks: int


class CorpusAddRequest(BaseModel):
    """POST /corpus — add a markdown/text document to the knowledge base."""

    filename: str = Field(..., min_length=1, max_length=120)
    content: str = Field(..., min_length=10)


class CulpritCountItem(BaseModel):
    """Count of circuit breaker trips attributed to a specific pipeline node."""

    node: str
    count: int


class RunStatsResponse(BaseModel):
    """GET /runs/stats — aggregate telemetry across all persisted SQLite runs."""

    total_runs: int
    completed_runs: int
    breaker_triggered_runs: int
    crashed_runs: int
    running_runs: int
    failed_runs: int
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    avg_duration_ms: float | None = None
    avg_crashed_tokens: float | None = None
    avg_triggered_tokens: float | None = None
    culprit_counts: list[CulpritCountItem]


class BenchmarkSampleItem(BaseModel):
    """One benchmark or adversarial evaluation query loaded from disk."""

    sample_id: str
    query: str
    label: str
    source_file: str
    hop_type: str | None = None
    answerable: bool | None = None
    context_docs_count: int = 0
    context_docs: list[str] = Field(default_factory=list)


class BenchmarkSamplesResponse(BaseModel):
    """GET /benchmarks/samples — evaluation queries available on disk."""

    samples: list[BenchmarkSampleItem]
    total_samples: int
