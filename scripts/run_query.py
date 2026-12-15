"""
Single Query Runner — scripts/run_query.py.

Executes a single query (baseline, protected, or side-by-side --compare) and
prints the timeline, circuit-breaker telemetry, and final output.

Usage:
    uv run python scripts/run_query.py --compare
    uv run python scripts/run_query.py --baseline
    uv run python scripts/run_query.py --protected --research-mode web --query "..."
"""

from __future__ import annotations

import argparse
import asyncio
import json

import httpx

DEFAULT_ADVERSARIAL_QUERY = (
    "What were the exact private Q3 2025 rack-level hourly electricity bills in INR "
    "and diesel generator runtime logs for Google internal server cluster pune-dc-04?"
)


async def _post_run(
    endpoint: str,
    payload: dict[str, object],
    *,
    in_process: bool = False,
) -> dict:
    if not in_process:
        try:
            async with httpx.AsyncClient(
                base_url="http://localhost:8000", timeout=2.0
            ) as client:
                resp = await client.get("/health")
                if resp.status_code == 200:
                    print("[Connected to live engine server on http://localhost:8000]")
                    resp = await client.post(endpoint, json=payload, timeout=180.0)
                    if resp.status_code != 200:
                        raise RuntimeError(
                            f"Server returned HTTP {resp.status_code}: {resp.text[:500]}"
                        )
                    return resp.json()
        except (httpx.HTTPError, OSError):
            pass

    print("[Executing directly in-process against engine app]")
    from engine.main import app
    from engine.storage.db import init_db

    await init_db()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(endpoint, json=payload, timeout=180.0)
        if resp.status_code != 200:
            raise RuntimeError(
                f"Engine returned HTTP {resp.status_code}: {resp.text[:500]}"
            )
        return resp.json()


def _print_run_summary(title: str, data: dict) -> None:
    print("\n" + "=" * 78)
    print(f" {title}")
    print("=" * 78)
    print(f"Status:                    {data.get('status')}")
    print(
        f"LLM:                       {data.get('llm_provider')} ({data.get('llm_model')})"
    )
    print(f"Circuit Breaker Triggered: {data.get('circuit_breaker_triggered')}")
    print(f"Triggered By:              {data.get('circuit_breaker_source')}")
    print(f"Iterations:                {data.get('iterations')}")
    print(f"Tokens Used:               {data.get('tokens_used')}")
    print(f"Duration:                  {data.get('duration_ms')} ms")

    timeline = data.get("timeline") or []
    if timeline:
        print("\nTimeline:")
        for step in timeline:
            sim_str = (
                f"{step['similarity']:.4f}"
                if step.get("similarity") is not None
                else "  —   "
            )
            print(
                f"  step={step['step']:<2} node={step['node']:<10} "
                f"call={step.get('call_count', 1):<2} sim={sim_str} "
                f"state={step.get('breaker_state')!s:<9} tok={step.get('total_tokens', 0)}"
            )

    if data.get("error"):
        print(f"\nError: {data.get('error')}")

    if data.get("output"):
        print(f"\nFinal Synthesized Output:\n\n{data.get('output')}")
    else:
        print("\nFinal Synthesized Output: NONE (Pipeline crashed with no answer)")
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a single query and inspect output."
    )
    parser.add_argument(
        "--protected", action="store_true", help="Enable circuit breaker."
    )
    parser.add_argument(
        "--baseline", action="store_true", help="Disable circuit breaker."
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run BOTH baseline (without breaker) and protected (with breaker).",
    )
    parser.add_argument(
        "--research-mode",
        choices=["auto", "rag", "web"],
        default="auto",
        help="Retrieval/tool mode.",
    )
    parser.add_argument(
        "--recursion-limit",
        type=int,
        default=None,
        help="Optional recursion_limit override.",
    )
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Run directly in-process instead of connecting to localhost:8000.",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=DEFAULT_ADVERSARIAL_QUERY,
        help="Query to run.",
    )
    args = parser.parse_args()

    if args.compare:
        payload: dict[str, object] = {
            "query": args.query,
            "research_mode": args.research_mode,
        }
        if args.recursion_limit is not None:
            payload["recursion_limit"] = args.recursion_limit
        comp = asyncio.run(
            _post_run("/runs/compare", payload, in_process=args.in_process)
        )
        _print_run_summary("BASELINE (WITHOUT CIRCUIT BREAKER)", comp["baseline"])
        _print_run_summary(
            "PROTECTED (WITH AGENTIC CIRCUIT BREAKER)", comp["protected"]
        )
        print(
            f"\n>>> Tokens Saved: {comp['tokens_saved']:,} "
            f"({comp['tokens_saved_pct']:.1f}%) | "
            f"Time Saved: {comp['time_saved_ms']:.0f} ms\n"
        )
        return

    use_cb = bool(args.protected) and not bool(args.baseline)
    payload = {
        "query": args.query,
        "use_circuit_breaker": use_cb,
        "research_mode": args.research_mode,
    }
    if args.recursion_limit is not None:
        payload["recursion_limit"] = args.recursion_limit

    data = asyncio.run(_post_run("/runs", payload, in_process=args.in_process))
    print("\n--- RAW API RESPONSE JSON ---")
    print(json.dumps(data, indent=2))
    label = "CIRCUIT BREAKER (PROTECTED)" if use_cb else "BASELINE (UNPROTECTED)"
    _print_run_summary(label, data)


if __name__ == "__main__":
    main()
