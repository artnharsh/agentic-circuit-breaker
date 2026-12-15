"""
Run Experiment Script — scripts/run_experiment.py.

Batch runner that evaluates up to 3 experimental arms across benchmark queries
(e.g. MuSiQue balanced answerable/unanswerable multi-hop dataset):
  1. baseline         (use_circuit_breaker=False — unprotected recursion_limit)
  2. exact_match      (use_circuit_breaker=True, detection_mode="exact_match")
  3. circuit_breaker  (use_circuit_breaker=True, detection_mode="semantic")

Usage:
    uv run python scripts/run_experiment.py --queries data/benchmarks/musique_eval.jsonl --delay 4
    uv run python scripts/run_experiment.py --limit 6 --arms baseline,exact_match,circuit_breaker
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_experiment")

DEFAULT_ARMS = ("baseline", "exact_match", "circuit_breaker")


async def run_arm(
    client: httpx.AsyncClient,
    *,
    query: str,
    arm: str,
    context_docs: list[str] | None,
    research_mode: str,
    half_open: float | None,
    open_thresh: float | None,
    window: int | None,
    disable_half_open: bool,
    recursion_limit: int | None,
) -> dict[str, Any]:
    """Execute one query under a specific experimental arm."""
    payload: dict[str, Any] = {
        "query": query,
        "research_mode": research_mode,
        "enable_half_open": not disable_half_open,
    }
    if context_docs is not None:
        payload["context_docs"] = context_docs
    if half_open is not None:
        payload["half_open_threshold"] = half_open
    if open_thresh is not None:
        payload["open_threshold"] = open_thresh
    if window is not None:
        payload["similarity_window"] = window
    if recursion_limit is not None:
        payload["recursion_limit"] = recursion_limit

    if arm == "baseline":
        payload["use_circuit_breaker"] = False
        payload["detection_mode"] = "semantic"
    elif arm == "exact_match":
        payload["use_circuit_breaker"] = True
        payload["detection_mode"] = "exact_match"
    elif arm == "circuit_breaker":
        payload["use_circuit_breaker"] = True
        payload["detection_mode"] = "semantic"
    else:
        raise ValueError(f"Unknown arm: {arm}")

    t0 = time.perf_counter()
    resp = await client.post("/runs", json=payload, timeout=180.0)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    if resp.status_code != 200:
        return {
            "status": "error",
            "error": f"HTTP {resp.status_code}: {resp.text[:300]}",
            "iterations": 0,
            "tokens_used": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "duration_ms": round(wall_ms, 2),
            "circuit_breaker_triggered": False,
            "circuit_breaker_source": None,
        }

    data = resp.json()
    return {
        "run_id": data.get("run_id"),
        "status": data.get("status"),
        "iterations": data.get("iterations", 0),
        "tokens_used": data.get("tokens_used") or 0,
        "prompt_tokens": data.get("prompt_tokens", 0),
        "completion_tokens": data.get("completion_tokens", 0),
        "duration_ms": data.get("duration_ms") or round(wall_ms, 2),
        "circuit_breaker_triggered": bool(data.get("circuit_breaker_triggered", False)),
        "circuit_breaker_source": data.get("circuit_breaker_source"),
        "trigger_iteration": data.get("trigger_iteration"),
        "llm_provider": data.get("llm_provider"),
        "llm_model": data.get("llm_model"),
        "output_preview": (data.get("output") or "")[:300],
    }


async def main_async(args: argparse.Namespace) -> None:
    query_file = Path(args.queries)
    if not query_file.exists():
        logger.error(f"Query file not found: {query_file}")
        sys.exit(1)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for arm in arms:
        if arm not in DEFAULT_ARMS:
            logger.error(f"Invalid arm '{arm}'. Must be in {DEFAULT_ARMS}.")
            sys.exit(1)

    queries: list[dict[str, Any]] = []
    for line in query_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            queries.append(json.loads(line))

    if args.limit:
        queries = queries[: args.limit]

    logger.info(f"Loaded {len(queries)} queries from {query_file} | Arms: {arms}")

    if args.base_url:
        logger.info(f"Connecting to server at: {args.base_url}")
        client_cm = httpx.AsyncClient(base_url=args.base_url)
    else:
        logger.info("Running in-process via engine FastAPI app...")
        from engine.main import app
        from engine.storage.db import init_db

        await init_db()
        transport = httpx.ASGITransport(app=app)
        client_cm = httpx.AsyncClient(transport=transport, base_url="http://test")

    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = (
        Path(args.output)
        if args.output
        else out_dir / f"experiment_results_{timestamp}.jsonl"
    )
    latest_path = out_dir / "experiment_results_latest.jsonl"

    results: list[dict[str, Any]] = []

    async with client_cm as client:
        for idx, item in enumerate(queries, 1):
            query = str(item["query"])
            answerable = item.get("answerable")
            if answerable is None:
                answerable = item.get("label", "thrashing") == "normal"
            label = str(item.get("label") or ("normal" if answerable else "thrashing"))
            context_docs = item.get("context_docs")
            research_mode = args.research_mode or ("rag" if context_docs else "auto")

            logger.info(
                f"\n[{idx}/{len(queries)}] ({label}, hop={item.get('hop_type', 'n/a')}): "
                f"{query[:72]}..."
            )

            arm_results: dict[str, dict[str, Any]] = {}
            for arm in arms:
                logger.info(f"  Running arm={arm}...")
                res = await run_arm(
                    client,
                    query=query,
                    arm=arm,
                    context_docs=context_docs,
                    research_mode=research_mode,
                    half_open=args.half_open,
                    open_thresh=args.open_thresh,
                    window=args.window,
                    disable_half_open=args.disable_half_open,
                    recursion_limit=args.recursion_limit,
                )
                arm_results[arm] = res
                logger.info(
                    f"    {arm:<15}: status={res['status']} | iters={res['iterations']} | "
                    f"tokens={res['tokens_used']:,} | src={res.get('circuit_breaker_source')}"
                )
                if args.delay > 0:
                    await asyncio.sleep(args.delay)

            base_tokens = arm_results.get("baseline", {}).get("tokens_used", 0)
            cb_tokens = arm_results.get("circuit_breaker", {}).get("tokens_used", 0)
            saved_tokens = (
                max(0, base_tokens - cb_tokens) if "baseline" in arm_results else 0
            )
            savings_pct = (
                (saved_tokens / base_tokens * 100.0) if base_tokens > 0 else 0.0
            )

            entry: dict[str, Any] = {
                "id": idx,
                "benchmark": item.get("benchmark", "custom"),
                "source_id": item.get("source_id"),
                "hop_type": item.get("hop_type", "n/a"),
                "query": query,
                "label": label,
                "answerable": bool(answerable),
                "baseline": arm_results.get("baseline"),
                "exact_match": arm_results.get("exact_match"),
                "treatment": arm_results.get("circuit_breaker"),
                "token_savings": saved_tokens,
                "token_savings_pct": round(savings_pct, 2),
                "timestamp": datetime.now(UTC).isoformat(),
            }
            results.append(entry)

    payload = "".join(json.dumps(r) + "\n" for r in results)
    out_path.write_text(payload, encoding="utf-8")
    latest_path.write_text(payload, encoding="utf-8")
    logger.info(
        f"\nExperiment complete. Saved {len(results)} rows to {out_path} and {latest_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 3-arm Agentic Circuit Breaker experiment."
    )
    parser.add_argument(
        "--queries",
        type=str,
        default="data/benchmarks/musique_eval.jsonl",
        help="Path to JSONL benchmark/query file.",
    )
    parser.add_argument(
        "--arms",
        type=str,
        default="baseline,exact_match,circuit_breaker",
        help="Comma-separated arms: baseline,exact_match,circuit_breaker.",
    )
    parser.add_argument("--output", type=str, default=None, help="Output JSONL path.")
    parser.add_argument(
        "--base-url", type=str, default=None, help="Running server URL."
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Limit number of queries."
    )
    parser.add_argument(
        "--delay", type=float, default=0.0, help="Seconds sleep between arm calls."
    )
    parser.add_argument(
        "--research-mode",
        type=str,
        choices=["auto", "rag", "web"],
        default=None,
        help="Force research mode ('rag', 'web', or 'auto').",
    )
    parser.add_argument(
        "--half-open", type=float, default=None, help="Override HALF_OPEN threshold."
    )
    parser.add_argument(
        "--open-thresh", type=float, default=None, help="Override OPEN threshold."
    )
    parser.add_argument(
        "--window", type=int, default=None, help="Override similarity window."
    )
    parser.add_argument(
        "--disable-half-open",
        action="store_true",
        help="Ablation: disable HALF_OPEN warning stage.",
    )
    parser.add_argument(
        "--recursion-limit", type=int, default=None, help="Override recursion limit."
    )
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
