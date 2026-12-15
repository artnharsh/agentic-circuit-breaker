"""
Ablation Study Script — scripts/run_ablation.py.

Runs sensitivity analysis over Agentic Circuit Breaker hyperparameters on a
mixed benchmark slice (answerable + unanswerable queries):
  - Threshold sensitivity: (0.80/0.90), (0.85/0.95), (0.90/0.98)
  - Window size sensitivity: W = 1, 2, 3
  - FSM design ablation: 2-stage (HALF_OPEN enabled) vs 1-stage (HALF_OPEN disabled)

Usage:
    uv run python scripts/run_ablation.py --queries data/benchmarks/musique_eval.jsonl --limit 10 --delay 4
"""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


@dataclass(frozen=True)
class AblationConfig:
    name: str
    half_open: float
    open_thresh: float
    window: int
    enable_half_open: bool


ABLATIONS: tuple[AblationConfig, ...] = (
    AblationConfig("Default (0.85/0.95, W=2, HALF_OPEN=on)", 0.85, 0.95, 2, True),
    AblationConfig("Aggressive (0.80/0.90, W=2, HALF_OPEN=on)", 0.80, 0.90, 2, True),
    AblationConfig("Conservative (0.90/0.98, W=2, HALF_OPEN=on)", 0.90, 0.98, 2, True),
    AblationConfig("Window W=1 (0.85/0.95, W=1, HALF_OPEN=on)", 0.85, 0.95, 1, True),
    AblationConfig("Window W=3 (0.85/0.95, W=3, HALF_OPEN=on)", 0.85, 0.95, 3, True),
    AblationConfig("No HALF_OPEN (0.85/0.95, W=2, 1-stage)", 0.85, 0.95, 2, False),
)


async def run_ablation_suite(args: argparse.Namespace) -> None:
    rows = [
        json.loads(line)
        for line in Path(args.queries).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        rows = rows[: args.limit]

    from engine.main import app
    from engine.storage.db import init_db

    await init_db()
    transport = httpx.ASGITransport(app=app)

    summary_rows: list[dict[str, Any]] = []
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        for cfg in ABLATIONS:
            tp = fp = tn = fn = 0
            tokens_list: list[int] = []
            for item in rows:
                answerable = bool(item.get("answerable", item.get("label") == "normal"))
                payload: dict[str, Any] = {
                    "query": item["query"],
                    "use_circuit_breaker": True,
                    "detection_mode": "semantic",
                    "half_open_threshold": cfg.half_open,
                    "open_threshold": cfg.open_thresh,
                    "similarity_window": cfg.window,
                    "enable_half_open": cfg.enable_half_open,
                    "research_mode": "rag" if item.get("context_docs") else "auto",
                }
                if item.get("context_docs"):
                    payload["context_docs"] = item["context_docs"]
                resp = await client.post("/runs", json=payload, timeout=180.0)
                data = resp.json()
                tripped = bool(data.get("circuit_breaker_triggered", False))
                tokens_list.append(int(data.get("tokens_used") or 0))

                if not answerable and tripped:
                    tp += 1
                elif not answerable and not tripped:
                    fn += 1
                elif answerable and tripped:
                    fp += 1
                else:
                    tn += 1

                if args.delay > 0:
                    await asyncio.sleep(args.delay)

            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1 = (
                (2 * precision * recall / (precision + recall))
                if (precision + recall)
                else 0.0
            )
            fpr = fp / max(fp + tn, 1)
            mean_tokens = sum(tokens_list) / max(len(tokens_list), 1)
            summary_rows.append(
                {
                    "config": cfg.name,
                    "tp": tp,
                    "fp": fp,
                    "tn": tn,
                    "fn": fn,
                    "precision": round(precision, 4),
                    "recall": round(recall, 4),
                    "f1": round(f1, 4),
                    "fpr": round(fpr, 4),
                    "mean_tokens": round(mean_tokens, 1),
                }
            )

    md_lines = [
        "# Ablation Study Report",
        "",
        f"**Dataset:** `{args.queries}` ($N={len(rows)}$ queries)",
        "",
        "| Configuration | Precision | Recall | F1 | FPR | Mean Tokens |",
        "|:---|:---:|:---:|:---:|:---:|:---:|",
    ]
    for row in summary_rows:
        md_lines.append(
            f"| {row['config']} | {row['precision']:.2%} | {row['recall']:.2%} | "
            f"{row['f1']:.3f} | {row['fpr']:.2%} | {row['mean_tokens']:,.1f} |"
        )

    out_path = Path(args.output)
    out_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Ablation report written to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run threshold/window/HALF_OPEN ablation study."
    )
    parser.add_argument(
        "--queries", type=str, default="data/benchmarks/musique_eval.jsonl"
    )
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--delay", type=float, default=0.0)
    parser.add_argument("--output", type=str, default="data/ablation_report.md")
    args = parser.parse_args()
    asyncio.run(run_ablation_suite(args))


if __name__ == "__main__":
    main()
