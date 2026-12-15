"""
Semantic RAG Retriever — chunking and cosine-similarity search over the corpus.

Uses the local all-MiniLM-L6-v2 embedding model from agentic_circuit_breaker
to chunk documents, embed them once (cached), and return top-k relevant chunks
with scores and source citations.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from agentic_circuit_breaker.embeddings import EmbeddingService

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CorpusChunk:
    """A single indexed chunk from a corpus document."""

    chunk_id: str
    source: str
    section: str
    text: str


@dataclass(frozen=True)
class RetrievedChunk:
    """Search result pairing a CorpusChunk with its relevance score."""

    chunk_id: str
    source: str
    section: str
    text: str
    score: float


@dataclass(frozen=True)
class SourceSummary:
    """Metadata summary for one indexed corpus document."""

    source: str
    chunk_count: int
    sections: list[str]


def resolve_corpus_dir(configured_dir: str = "") -> Path:
    """Resolve the corpus directory path relative to repo root if needed."""
    repo_root = Path(__file__).parents[5]
    raw = configured_dir.strip()
    if not raw:
        return repo_root / "data" / "corpus"
    path = Path(raw)
    if path.is_absolute():
        return path
    candidate = repo_root / raw
    return candidate if candidate.exists() else path


def load_corpus_documents(corpus_dir: Path | None = None) -> list[tuple[str, str]]:
    """Load all .md and .txt files from corpus_dir as (filename, content) pairs."""
    target_dir = corpus_dir or resolve_corpus_dir()
    if not target_dir.exists():
        logger.warning(f"Corpus directory not found: {target_dir}")
        return []

    docs: list[tuple[str, str]] = []
    for pattern in ("*.md", "*.txt"):
        for file in sorted(target_dir.glob(pattern)):
            try:
                content = file.read_text(encoding="utf-8").strip()
                if content:
                    docs.append((file.name, content))
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"Failed reading corpus file {file}: {exc}")
    return docs


def chunk_document(source: str, text: str, max_chars: int = 550) -> list[CorpusChunk]:
    """Split a markdown/text document into section-aware chunks."""
    chunks: list[CorpusChunk] = []
    current_section = "Overview"
    buffer: list[str] = []
    idx = 0

    def flush_buffer() -> None:
        nonlocal idx
        combined = "\n\n".join(buffer).strip()
        buffer.clear()
        if not combined:
            return
        if len(combined) <= max_chars:
            idx += 1
            chunks.append(
                CorpusChunk(
                    chunk_id=f"{source}#c{idx}",
                    source=source,
                    section=current_section,
                    text=combined,
                )
            )
            return

        # Split long paragraphs cleanly at sentence boundaries when possible
        sentences = re.split(r"(?<=[.!?])\s+", combined)
        part: list[str] = []
        part_len = 0
        for sent in sentences:
            if part and part_len + len(sent) > max_chars:
                idx += 1
                chunks.append(
                    CorpusChunk(
                        chunk_id=f"{source}#c{idx}",
                        source=source,
                        section=current_section,
                        text=" ".join(part).strip(),
                    )
                )
                part = [sent]
                part_len = len(sent)
            else:
                part.append(sent)
                part_len += len(sent) + 1
        if part:
            idx += 1
            chunks.append(
                CorpusChunk(
                    chunk_id=f"{source}#c{idx}",
                    source=source,
                    section=current_section,
                    text=" ".join(part).strip(),
                )
            )

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            if sum(len(b) for b in buffer) >= max_chars:
                flush_buffer()
            continue
        if stripped.startswith("#"):
            flush_buffer()
            current_section = stripped.lstrip("#").strip()
        else:
            if buffer and not raw_line.startswith((" ", "\t", "-", "*", ">")):
                buffer.append(stripped)
            elif buffer:
                buffer[-1] = f"{buffer[-1]}\n{stripped}"
            else:
                buffer.append(stripped)
            if sum(len(b) for b in buffer) >= max_chars:
                flush_buffer()

    flush_buffer()
    return chunks


class SemanticCorpusIndex:
    """
    In-memory vector + lexical hybrid index over document chunks.

    Automatically rebuilds when the input document set changes.
    """

    def __init__(self, embedder: EmbeddingService | None = None) -> None:
        self._embedder = embedder or EmbeddingService()
        self._fingerprint: str = ""
        self._chunks: list[CorpusChunk] = []
        self._matrix: np.ndarray | None = None

    def ensure_indexed(self, docs: list[tuple[str, str]] | list[str]) -> None:
        """Index documents if they have not been indexed or have changed."""
        normalized: list[tuple[str, str]] = []
        for i, item in enumerate(docs, 1):
            if isinstance(item, tuple):
                normalized.append(item)
            elif item.startswith("# Source: "):
                first_nl = item.find("\n")
                src_name = (
                    item[len("# Source: ") : first_nl].strip()
                    if first_nl != -1
                    else f"doc_{i:02d}.md"
                )
                body = item[first_nl + 1 :].strip() if first_nl != -1 else item
                normalized.append((src_name, body))
            else:
                normalized.append((f"doc_{i:02d}.md", item))

        fp_hash = hashlib.sha256(
            "\n".join(f"{name}:{len(body)}:{hash(body)}" for name, body in normalized).encode(
                "utf-8"
            )
        ).hexdigest()

        if fp_hash == self._fingerprint and self._matrix is not None:
            return

        chunks: list[CorpusChunk] = []
        for source, body in normalized:
            chunks.extend(chunk_document(source, body))

        self._chunks = chunks
        self._fingerprint = fp_hash

        if not chunks:
            self._matrix = np.zeros((0, 384), dtype=np.float64)
            return

        texts = [f"{c.source} | {c.section}\n{c.text}" for c in chunks]
        vectors = self._embedder.embed_batch(texts)
        self._matrix = np.array(vectors, dtype=np.float64)
        logger.info(f"[RAG] Indexed {len(chunks)} chunks from {len(normalized)} corpus documents.")

    def search(
        self,
        query: str,
        docs: list[tuple[str, str]] | list[str],
        *,
        top_k: int = 4,
        min_score: float = 0.15,
    ) -> list[RetrievedChunk]:
        """Search indexed chunks using hybrid cosine + lexical overlap scoring."""
        self.ensure_indexed(docs)
        if not self._chunks or self._matrix is None or len(self._chunks) == 0:
            return []

        q_vec = np.array(self._embedder.embed(query), dtype=np.float64)
        q_norm = np.linalg.norm(q_vec)
        if q_norm > 1e-10:
            q_vec = q_vec / q_norm

        # Embeddings from SentenceTransformer are normalized; normalize safely anyway
        norms = np.linalg.norm(self._matrix, axis=1, keepdims=True)
        safe_norms = np.where(norms > 1e-10, norms, 1.0)
        norm_matrix = self._matrix / safe_norms
        semantic_scores = norm_matrix @ q_vec

        query_terms = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2}

        scored: list[RetrievedChunk] = []
        for idx, chunk in enumerate(self._chunks):
            sem_score = float(semantic_scores[idx])
            if query_terms:
                chunk_terms = set(re.findall(r"[a-z0-9]+", f"{chunk.section} {chunk.text}".lower()))
                lexical = len(query_terms & chunk_terms) / len(query_terms)
            else:
                lexical = 0.0
            combined = 0.85 * sem_score + 0.15 * lexical
            if combined >= min_score:
                scored.append(
                    RetrievedChunk(
                        chunk_id=chunk.chunk_id,
                        source=chunk.source,
                        section=chunk.section,
                        text=chunk.text,
                        score=round(combined, 4),
                    )
                )

        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]

    def list_sources(self, docs: list[tuple[str, str]] | list[str]) -> list[SourceSummary]:
        """Summarize indexed document sources and sections."""
        self.ensure_indexed(docs)
        counts: dict[str, int] = {}
        sections_map: dict[str, list[str]] = {}
        for chunk in self._chunks:
            counts[chunk.source] = counts.get(chunk.source, 0) + 1
            sec_list = sections_map.setdefault(chunk.source, [])
            if chunk.section not in sec_list:
                sec_list.append(chunk.section)
        return [
            SourceSummary(
                source=src,
                chunk_count=counts[src],
                sections=sections_map[src],
            )
            for src in counts
        ]


_DEFAULT_INDEX: SemanticCorpusIndex | None = None


def get_corpus_index() -> SemanticCorpusIndex:
    """Return the shared SemanticCorpusIndex singleton."""
    global _DEFAULT_INDEX
    if _DEFAULT_INDEX is None:
        _DEFAULT_INDEX = SemanticCorpusIndex()
    return _DEFAULT_INDEX
