"""
Fetch MuSiQue Benchmark Subset — scripts/fetch_benchmark.py.

Downloads real multi-hop QA items from HuggingFace `bdsaglam/musique` (validation
split of the full configuration containing both answerable and unanswerable queries)
and freezes a balanced, reproducible evaluation file at:
  data/benchmarks/musique_eval.jsonl

Each row includes:
  - id, query, hop_type (2hop/3hop/4hop), answerable (bool), answer, answer_aliases
  - label: "normal" (answerable=True) or "thrashing" (answerable=False)
  - context_docs: the exact ~20 Wikipedia paragraphs from MuSiQue formatted as
    "# Source: <title>\\n\\n<paragraph_text>"
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import httpx

_DATASETS_SERVER_URL = "https://datasets-server.huggingface.co/rows"


def _fetch_page(offset: int, length: int = 100) -> list[dict[str, Any]]:
    resp = httpx.get(
        _DATASETS_SERVER_URL,
        params={
            "dataset": "bdsaglam/musique",
            "config": "default",
            "split": "validation",
            "offset": offset,
            "length": length,
        },
        timeout=30.0,
    )
    resp.raise_for_status()
    payload = resp.json()
    return [entry["row"] for entry in payload.get("rows", [])]


def _format_row(row: dict[str, Any]) -> dict[str, Any]:
    raw_id = str(row.get("id", ""))
    hop_type = raw_id.split("__", 1)[0] if "__" in raw_id else "unknown"
    paragraphs = row.get("paragraphs") or []
    context_docs: list[str] = []
    for p in paragraphs:
        title = str(p.get("title", "Wikipedia")).strip()
        text = str(p.get("paragraph_text", "")).strip()
        if text:
            context_docs.append(f"# Source: {title}\n\n{text}")

    answerable = bool(row.get("answerable", False))
    return {
        "benchmark": "musique",
        "source_id": raw_id,
        "hop_type": hop_type,
        "query": str(row.get("question", "")).strip(),
        "answerable": answerable,
        "label": "normal" if answerable else "thrashing",
        "answer": str(row.get("answer", "")),
        "answer_aliases": list(row.get("answer_aliases") or []),
        "context_docs": context_docs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch balanced MuSiQue evaluation subset."
    )
    parser.add_argument(
        "--answerable", type=int, default=20, help="Number of answerable queries."
    )
    parser.add_argument(
        "--unanswerable", type=int, default=20, help="Number of unanswerable queries."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random sampling seed.")
    parser.add_argument(
        "--output",
        type=str,
        default="data/benchmarks/musique_eval.jsonl",
        help="Destination JSONL path.",
    )
    args = parser.parse_args()

    ans_pool: list[dict[str, Any]] = []
    unans_pool: list[dict[str, Any]] = []

    # Pull slices across the validation split to collect enough of both classes
    for offset in range(0, 1200, 100):
        if (
            len(ans_pool) >= args.answerable * 3
            and len(unans_pool) >= args.unanswerable * 3
        ):
            break
        rows = _fetch_page(offset=offset, length=100)
        if not rows:
            break
        for row in rows:
            formatted = _format_row(row)
            if not formatted["query"] or not formatted["context_docs"]:
                continue
            if formatted["answerable"]:
                ans_pool.append(formatted)
            else:
                unans_pool.append(formatted)

    rng = random.Random(args.seed)
    rng.shuffle(ans_pool)
    rng.shuffle(unans_pool)

    selected = unans_pool[: args.unanswerable] + ans_pool[: args.answerable]
    rng.shuffle(selected)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for idx, item in enumerate(selected, 1):
            item["id"] = idx
            f.write(json.dumps(item) + "\n")

    print(
        f"Saved {len(selected)} MuSiQue queries to {out_path} "
        f"(unanswerable={min(len(unans_pool), args.unanswerable)}, "
        f"answerable={min(len(ans_pool), args.answerable)})"
    )


if __name__ == "__main__":
    main()
