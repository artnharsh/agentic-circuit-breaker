"""
Corpus API — /corpus

Allows inspecting the indexed knowledge base and adding new documents
for real multi-agent RAG testing from scripts or the React dashboard.
"""

from __future__ import annotations

import re
from pathlib import Path

from fastapi import APIRouter, HTTPException

from engine.api.schemas import (
    CorpusAddRequest,
    CorpusDocumentItem,
    CorpusListResponse,
)
from engine.config import get_settings
from engine.rag.retriever import (
    get_corpus_index,
    load_corpus_documents,
    resolve_corpus_dir,
)

router = APIRouter(prefix="/corpus", tags=["Corpus"])


@router.get("", response_model=CorpusListResponse, summary="List indexed corpus documents")
async def list_corpus() -> CorpusListResponse:
    """List documents, section headings, and chunk counts in the RAG corpus."""
    settings = get_settings()
    corpus_dir = resolve_corpus_dir(settings.corpus_dir)
    docs = load_corpus_documents(corpus_dir)
    index = get_corpus_index()
    sources = index.list_sources(docs)

    items = [
        CorpusDocumentItem(
            source=src.source,
            chunk_count=src.chunk_count,
            sections=src.sections,
        )
        for src in sources
    ]
    total_chunks = sum(item.chunk_count for item in items)
    return CorpusListResponse(
        documents=items,
        total_documents=len(items),
        total_chunks=total_chunks,
    )


@router.post("", response_model=CorpusDocumentItem, summary="Add a document to the RAG corpus")
async def add_corpus_document(request: CorpusAddRequest) -> CorpusDocumentItem:
    """Save a markdown/text document to the corpus directory and index it."""
    safe_name = Path(request.filename).name
    if not re.match(r"^[A-Za-z0-9._-]+$", safe_name):
        raise HTTPException(status_code=422, detail="Invalid filename characters.")
    if not safe_name.endswith((".md", ".txt")):
        safe_name = f"{safe_name}.md"

    settings = get_settings()
    corpus_dir = resolve_corpus_dir(settings.corpus_dir)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    target = corpus_dir / safe_name
    target.write_text(request.content.strip() + "\n", encoding="utf-8")

    docs = load_corpus_documents(corpus_dir)
    index = get_corpus_index()
    sources = index.list_sources(docs)
    for src in sources:
        if src.source == safe_name:
            return CorpusDocumentItem(
                source=src.source,
                chunk_count=src.chunk_count,
                sections=src.sections,
            )
    raise HTTPException(status_code=500, detail="Document saved but failed to index.")
