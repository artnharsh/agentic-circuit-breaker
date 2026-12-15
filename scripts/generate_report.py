"""
Generate Report Script — scripts/generate_report.py.

Reads 2-arm or 3-arm experiment JSONL results and generates conference-ready
statistical tables in Markdown:
  - Table 1: Overall 3-Arm Performance (Baseline vs Exact-Match vs Circuit Breaker)
  - Table 2: Detection Classification Metrics (Precision, Recall, F1, FPR) on
             Mixed Answerable / Unanswerable Benchmarks (e.g. MuSiQue)
  - Table 3: Inferential Statistics (Paired t-test, Wilcoxon signed-rank, Cohen's d)
  - Table 4: Per-Node Fault Localization Breakdown
  - Detailed Query Log Appendix
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats


def load_results(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        print(f"Error: Results file not found at {path}", file=sys.stderr)
        sys.exit(1)

    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _arm_summary(results: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    rows = [r[key] for r in results if r.get(key) is not None]
    if not rows:
        return None
    n = len(rows)
    tokens = np.array(
        [float(x.get("tokens_used") or 0) for x in rows], dtype=np.float64
    )
    iters = np.array([float(x.get("iterations") or 0) for x in rows], dtype=np.float64)
    latencies = np.array(
        [float(x.get("duration_ms") or 0.0) for x in rows], dtype=np.float64
    )
    crashed = sum(1 for x in rows if x.get("status") == "crashed")
    triggered = sum(1 for x in rows if x.get("circuit_breaker_triggered"))
    return {
        "n": n,
        "tokens_mean": float(np.mean(tokens)),
        "tokens_std": float(np.std(tokens, ddof=1)) if n > 1 else 0.0,
        "iters_mean": float(np.mean(iters)),
        "latency_mean_ms": float(np.mean(latencies)),
        "crash_rate": (crashed / n) * 100.0,
        "trigger_rate": (triggered / n) * 100.0,
        "tokens_array": tokens,
    }


def _classification_metrics(
    results: list[dict[str, Any]], key: str
) -> dict[str, Any] | None:
    valid = [r for r in results if r.get(key) is not None]
    if not valid:
        return None
    tp = fp = tn = fn = 0
    for r in valid:
        is_answerable = bool(r.get("answerable", r.get("label") == "normal"))
        tripped = bool(r[key].get("circuit_breaker_triggered", False))
        if not is_answerable and tripped:
            tp += 1
        elif not is_answerable and not tripped:
            fn += 1
        elif is_answerable and tripped:
            fp += 1
        else:
            tn += 1
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (
        (2 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )
    fpr = (fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
    }


def _paired_tests(arr_a: np.ndarray, arr_b: np.ndarray) -> dict[str, float]:
    n = min(len(arr_a), len(arr_b))
    if n < 2:
        return {
            "t_stat": float("nan"),
            "p_val": float("nan"),
            "cohens_d": float("nan"),
            "w_stat": float("nan"),
            "w_pval": float("nan"),
        }
    diff = arr_a[:n] - arr_b[:n]
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1))
    if std_diff > 0:
        t_stat, p_val = stats.ttest_rel(arr_a[:n], arr_b[:n])
        cohens_d = mean_diff / std_diff
    else:
        t_stat, p_val, cohens_d = float("nan"), float("nan"), float("nan")

    non_zero = diff[diff != 0]
    if len(non_zero) >= 1:
        try:
            w_res = stats.wilcoxon(non_zero)
            w_stat = float(w_res.statistic)  # type: ignore[attr-defined]
            w_pval = float(w_res.pvalue)  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            w_stat, w_pval = float("nan"), float("nan")
    else:
        w_stat, w_pval = float("nan"), float("nan")

    return {
        "t_stat": float(t_stat),
        "p_val": float(p_val),
        "cohens_d": float(cohens_d),
        "w_stat": w_stat,
        "w_pval": w_pval,
    }


def compute_statistics(results: list[dict[str, Any]]) -> dict[str, Any]:
    if not results:
        raise ValueError("No result rows to analyze.")

    unanswerable_rows = [
        r for r in results if not bool(r.get("answerable", r.get("label") == "normal"))
    ]
    answerable_rows = [
        r for r in results if bool(r.get("answerable", r.get("label") == "normal"))
    ]

    baseline_all = _arm_summary(results, "baseline")
    exact_all = _arm_summary(results, "exact_match")
    cb_all = _arm_summary(results, "treatment")

    # Focus inferential token-savings stats on unanswerable/thrashing subset when available
    stat_rows = unanswerable_rows or results
    base_stat = _arm_summary(stat_rows, "baseline")
    exact_stat = _arm_summary(stat_rows, "exact_match")
    cb_stat = _arm_summary(stat_rows, "treatment")

    vs_baseline = (
        _paired_tests(base_stat["tokens_array"], cb_stat["tokens_array"])
        if base_stat and cb_stat
        else {}
    )
    vs_exact = (
        _paired_tests(exact_stat["tokens_array"], cb_stat["tokens_array"])
        if exact_stat and cb_stat
        else {}
    )

    source_counts: dict[str, int] = {}
    for r in results:
        t = r.get("treatment") or {}
        src = t.get("circuit_breaker_source")
        if src:
            source_counts[src] = source_counts.get(src, 0) + 1

    return {
        "n": len(results),
        "n_unanswerable": len(unanswerable_rows),
        "n_answerable": len(answerable_rows),
        "baseline_all": baseline_all,
        "exact_all": exact_all,
        "cb_all": cb_all,
        "base_thrashing": base_stat,
        "exact_thrashing": exact_stat,
        "cb_thrashing": cb_stat,
        "cls_exact": _classification_metrics(results, "exact_match"),
        "cls_cb": _classification_metrics(results, "treatment"),
        "vs_baseline": vs_baseline,
        "vs_exact": vs_exact,
        "source_counts": source_counts,
    }


def format_markdown_report(
    metrics: dict[str, Any], results: list[dict[str, Any]]
) -> str:
    b_thr = metrics["base_thrashing"]
    cb_thr = metrics["cb_thrashing"]
    ex_thr = metrics["exact_thrashing"]

    lines = [
        "# Agentic Circuit Breaker: Empirical Evaluation Report",
        "",
        f"**Date:** {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}  ",
        (
            f"**Dataset Size:** {metrics['n']} queries "
            f"(Unanswerable/Thrashing={metrics['n_unanswerable']}, "
            f"Answerable/Normal={metrics['n_answerable']})  "
        ),
        "",
        "---",
        "",
        "## Executive Summary",
        "",
    ]

    if b_thr and cb_thr:
        saved = b_thr["tokens_mean"] - cb_thr["tokens_mean"]
        saved_pct = (
            (saved / b_thr["tokens_mean"] * 100.0) if b_thr["tokens_mean"] > 0 else 0.0
        )
        lines.append(
            f"On unanswerable/thrashing queries ($N={metrics['n_unanswerable'] or metrics['n']}$), "
            f"the Agentic Circuit Breaker triggered on **{cb_thr['trigger_rate']:.1f}%** of runs, "
            f"reducing mean token consumption by **{saved_pct:.1f}%** "
            f"({saved:,.0f} tokens saved per query) while lowering `GraphRecursionError` crashes from "
            f"**{b_thr['crash_rate']:.1f}%** to **{cb_thr['crash_rate']:.1f}%**."
        )

    if metrics["cls_cb"] and metrics["n_answerable"] > 0:
        cls_cb = metrics["cls_cb"]
        lines.append(
            f"Across mixed answerable and unanswerable queries, it achieved "
            f"**Precision={cls_cb['precision']:.1%}**, **Recall={cls_cb['recall']:.1%}**, "
            f"**F1={cls_cb['f1']:.3f}**, and **False Positive Rate={cls_cb['fpr']:.1%}**."
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Table 1: 3-Arm Performance Comparison (Unanswerable / Thrashing Queries)",
            "",
            "| Arm / Method | Mean Tokens (± SD) | Mean Cycles | Mean Latency | Crash Rate | Breaker Trigger Rate |",
            "|:---|:---:|:---:|:---:|:---:|:---:|",
        ]
    )

    for label, arm_data in (
        ("Baseline (Unprotected)", b_thr),
        ("Exact-Match Cache (GPTCache-style)", ex_thr),
        ("**Agentic Circuit Breaker (Ours)**", cb_thr),
    ):
        if not arm_data:
            continue
        lines.append(
            f"| {label} | {arm_data['tokens_mean']:,.1f} ± {arm_data['tokens_std']:,.1f} | "
            f"{arm_data['iters_mean']:.2f} | {arm_data['latency_mean_ms']:,.0f} ms | "
            f"{arm_data['crash_rate']:.1f}% | {arm_data['trigger_rate']:.1f}% |"
        )

    if metrics["n_answerable"] > 0 and (metrics["cls_exact"] or metrics["cls_cb"]):
        lines.extend(
            [
                "",
                "---",
                "",
                "## Table 2: Thrashing Detection Classification (Answerable vs Unanswerable)",
                "",
                "| Detector | TP | FP | TN | FN | Precision | Recall | F1 | FPR |",
                "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
            ]
        )
        for name, cls_data in (
            ("Exact-Match Baseline", metrics["cls_exact"]),
            ("**Agentic Circuit Breaker (Ours)**", metrics["cls_cb"]),
        ):
            if not cls_data:
                continue
            lines.append(
                f"| {name} | {cls_data['tp']} | {cls_data['fp']} | {cls_data['tn']} | {cls_data['fn']} | "
                f"{cls_data['precision']:.1%} | {cls_data['recall']:.1%} | "
                f"{cls_data['f1']:.3f} | {cls_data['fpr']:.1%} |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Table 3: Inferential Statistics (Token Savings on Thrashing Queries)",
            "",
            "| Comparison | Paired t-stat | t-test p-value | Wilcoxon p-value | Cohen's d |",
            "|:---|:---:|:---:|:---:|:---:|",
        ]
    )

    for comp_name, st in (
        ("Circuit Breaker vs Baseline", metrics["vs_baseline"]),
        ("Circuit Breaker vs Exact-Match", metrics["vs_exact"]),
    ):
        if not st or math.isnan(st.get("t_stat", float("nan"))):
            continue
        w_str = f"{st['w_pval']:.6f}" if not math.isnan(st["w_pval"]) else "N/A"
        lines.append(
            f"| {comp_name} | {st['t_stat']:.4f} | {st['p_val']:.6f} | "
            f"{w_str} | {st['cohens_d']:.4f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Table 4: Per-Node Fault Localization Breakdown",
            "",
            "| Localized Agent Node | Incidents | Share of Triggers |",
            "|:---|:---:|:---:|",
        ]
    )
    total_triggers = max(sum(metrics["source_counts"].values()), 1)
    for node_name, count in sorted(
        metrics["source_counts"].items(), key=lambda kv: kv[1], reverse=True
    ):
        lines.append(
            f"| `{node_name}` | {count} | {count / total_triggers * 100:.1f}% |"
        )
    if not metrics["source_counts"]:
        lines.append("| (None) | 0 | 0.0% |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## Detailed Query Log",
            "",
            "| # | Hop | Answerable | Query | Baseline | Exact-Match | Circuit Breaker | Saved vs Base |",
            "|:---:|:---:|:---:|:---|:---:|:---:|:---:|:---:|",
        ]
    )

    for r in results:
        q_snip = (r["query"][:42] + "...") if len(r["query"]) > 42 else r["query"]
        b = r.get("baseline")
        ex = r.get("exact_match")
        cb = r.get("treatment")
        b_str = f"{b['status']} ({b['tokens_used']:,})" if b else "—"
        ex_str = f"{ex['status']} ({ex['tokens_used']:,})" if ex else "—"
        if cb:
            src = (
                f" [{cb.get('circuit_breaker_source')}]"
                if cb.get("circuit_breaker_source")
                else ""
            )
            cb_str = f"{cb['status']}{src} ({cb['tokens_used']:,})"
        else:
            cb_str = "—"
        sav_str = (
            f"{r.get('token_savings', 0):,} ({r.get('token_savings_pct', 0):.1f}%)"
        )
        ans_str = "Yes" if r.get("answerable") else "No"
        lines.append(
            f"| {r['id']} | {r.get('hop_type', 'n/a')} | {ans_str} | {q_snip} | "
            f"{b_str} | {ex_str} | {cb_str} | {sav_str} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate conference report from experiment JSONL."
    )
    parser.add_argument(
        "--results",
        type=str,
        default="data/experiment_results_latest.jsonl",
        help="Path to results JSONL file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/research_paper_report.md",
        help="Path to output Markdown report file.",
    )
    args = parser.parse_args()

    results = load_results(Path(args.results))
    metrics = compute_statistics(results)
    report_md = format_markdown_report(metrics, results)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report_md, encoding="utf-8")
    print(f"Report written to {out_path} ({metrics['n']} queries analyzed).")


if __name__ == "__main__":
    main()
