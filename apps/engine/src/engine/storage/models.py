"""
Storage — models.py

SQLAlchemy ORM models for the structured log store.

Tables:
  - Run           : one row per pipeline invocation (including config, model, summary)
  - IterationLog  : one row per node call (planner / researcher / analyst / critic / writer)
                    stores embedding vector, cosine similarity, token counts, and breaker state
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class Run(Base):
    """One row per POST /runs invocation."""

    __tablename__ = "runs"

    id = Column(String(36), primary_key=True)
    """UUID string — matches RunResponse.run_id."""

    query = Column(Text, nullable=False)
    """The original user query."""

    status = Column(String(32), nullable=False, default="running")
    """One of: running / completed / crashed / breaker_triggered."""

    iterations = Column(Integer, nullable=False, default=0)
    """Number of multi-agent cycles completed."""

    circuit_breaker_enabled = Column(Boolean, nullable=False, default=False)
    """Whether active circuit breaker intervention was enabled."""

    circuit_breaker_triggered = Column(Boolean, nullable=False, default=False)
    """True if the breaker fired during this run."""

    circuit_breaker_source = Column(String(64), nullable=True)
    """Specific agent node that triggered the breaker."""

    trigger_iteration = Column(Integer, nullable=True)
    """Node call count at which the breaker fired."""

    llm_provider = Column(String(32), nullable=True)
    """Configured provider (mock / groq / openai / anthropic)."""

    llm_model = Column(String(128), nullable=True)
    """Configured model identifier."""

    duration_ms = Column(Float, nullable=True)
    """End-to-end execution latency in milliseconds."""

    total_prompt_tokens = Column(Integer, nullable=True)
    """Sum of prompt tokens across all node calls."""

    total_completion_tokens = Column(Integer, nullable=True)
    """Sum of completion tokens across all node calls."""

    node_reports_json = Column(Text, nullable=True)
    """JSON-serialized per-node summary metrics."""

    final_output = Column(Text, nullable=True)
    """The final answer (null if crashed)."""

    error = Column(Text, nullable=True)
    """Error message (null unless crashed)."""

    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
    )
    updated_at = Column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        onupdate=_utcnow,
    )


class IterationLog(Base):
    """One row per node invocation within a run."""

    __tablename__ = "iteration_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)

    run_id = Column(String(36), nullable=False, index=True)
    """Foreign key to Run.id."""

    iteration = Column(Integer, nullable=False)
    """Sequential 1-indexed step counter within the run."""

    call_count = Column(Integer, nullable=True)
    """Per-node invocation count (1-indexed)."""

    node = Column(String(32), nullable=False)
    """Node name: planner | researcher | analyst | critic | writer."""

    embedding_json = Column(Text, nullable=True)
    """JSON-serialized embedding vector."""

    embedding_dim = Column(Integer, nullable=True)
    """Dimensionality of the embedding vector."""

    similarity = Column(Float, nullable=True)
    """Cosine similarity score vs N-window-back embedding (null on warmup calls)."""

    prompt_tokens = Column(Integer, nullable=True)
    """Input/prompt tokens for this node call."""

    completion_tokens = Column(Integer, nullable=True)
    """Output/completion tokens for this node call."""

    breaker_state = Column(String(16), nullable=True)
    """CLOSED | HALF_OPEN | OPEN."""

    input_text = Column(Text, nullable=True)
    """Truncated input content for inspection."""

    output_text = Column(Text, nullable=True)
    """Truncated output content for inspection."""

    timestamp = Column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
    )

    def get_embedding(self) -> list[float] | None:
        """Deserialize the stored embedding from JSON."""
        if self.embedding_json is None:
            return None
        return json.loads(self.embedding_json)

    def set_embedding(self, vec: list[float]) -> None:
        """Serialize a float vector to JSON for storage."""
        self.embedding_json = json.dumps(vec)
        self.embedding_dim = len(vec)
