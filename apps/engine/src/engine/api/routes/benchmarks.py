"""
Benchmarks API — /benchmarks

Reads real evaluation queries directly from data/benchmarks/*.jsonl and
data/adversarial_queries/*.jsonl so the dashboard never embeds hardcoded samples.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Query

from engine.api.schemas import BenchmarkSampleItem, BenchmarkSamplesResponse
from engine.rag.retriever import resolve_corpus_dir

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/benchmarks", tags=["Benchmarks"])


def _resolve_data_dir() -> Path:
    """Resolve the repository data/ directory using the shared retriever path helper."""
    return resolve_corpus_dir().parent


def _read_jsonl_samples(path: Path, source_file: str) -> list[BenchmarkSampleItem]:
    """Parse one JSONL evaluation dataset into BenchmarkSampleItem entries."""
    if not path.is_file():
        return []

    items: list[BenchmarkSampleItem] = []
    for idx, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            logger.warning("Skipping malformed line %d in %s: %s", idx, path.name, exc)
            continue

        if not isinstance(record, dict):
            continue
        query = str(record.get("query") or "").strip()
        if not query:
            continue

        raw_docs = record.get("context_docs")
        docs = [str(doc) for doc in raw_docs] if isinstance(raw_docs, list) else []
        raw_id = record.get("source_id") or record.get("id") or idx
        sample_id = f"{path.stem}:{raw_id}"
        label = str(record.get("label") or ("normal" if record.get("answerable") else "thrashing"))
        hop_type = str(record["hop_type"]) if record.get("hop_type") is not None else None
        answerable = bool(record["answerable"]) if "answerable" in record else None

        items.append(
            BenchmarkSampleItem(
                sample_id=sample_id,
                query=query,
                label=label,
                source_file=source_file,
                hop_type=hop_type,
                answerable=answerable,
                context_docs_count=len(docs),
                context_docs=docs,
            )
        )
    return items


@router.get("/samples", response_model=BenchmarkSamplesResponse, summary="List evaluation samples")
async def get_benchmark_samples(
    include_context: Annotated[bool, Query()] = True,
    limit: Annotated[int, Query(ge=1, le=200)] = 60,
) -> BenchmarkSamplesResponse:
    """Return real benchmark & adversarial queries loaded from repository JSONL files."""
    data_dir = _resolve_data_dir()
    candidate_files: list[tuple[Path, str]] = [
        (data_dir / "benchmarks" / "musique_eval.jsonl", "benchmarks/musique_eval.jsonl"),
        (
            data_dir / "adversarial_queries" / "thrashing.jsonl",
            "adversarial_queries/thrashing.jsonl",
        ),
        (data_dir / "adversarial_queries" / "normal.jsonl", "adversarial_queries/normal.jsonl"),
    ]

    all_samples: list[BenchmarkSampleItem] = []
    for file_path, rel_name in candidate_files:
        parsed = _read_jsonl_samples(file_path, rel_name)
        if not include_context:
            parsed = [item.model_copy(update={"context_docs": []}) for item in parsed]
        all_samples.extend(parsed)

    sliced = all_samples[:limit]
    return BenchmarkSamplesResponse(samples=sliced, total_samples=len(all_samples))
