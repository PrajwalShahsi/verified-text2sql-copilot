"""30-Question Golden Evaluation Harness for the Verified Text-to-SQL Analytics Copilot."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
from decimal import Decimal
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CopilotSettings
from src.copilot import BaseLLMProvider, Text2SQLCopilot
from src.guardrails import execute_readonly_sql
from src.semantic_layer import SemanticLayer

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _normalize_cell(val: Any) -> tuple[str, Any]:
    """Normalize scalar cell into `(kind, canonical_value)` for value-equivalence checks."""
    if val is None or val is pd.NA:
        return ("null", None)
    if isinstance(val, float) and math.isnan(val):
        return ("null", None)
    try:
        if pd.isna(val):
            return ("null", None)
    except (TypeError, ValueError):
        pass

    if isinstance(val, (bool, np.bool_)):
        return ("bool", bool(val))

    if isinstance(val, (int, float, Decimal, np.number)):
        fval = float(val)
        if math.isnan(fval):
            return ("null", None)
        return ("num", fval)

    if isinstance(val, pd.Timestamp):
        if val.hour == 0 and val.minute == 0 and val.second == 0:
            return ("date", val.strftime("%Y-%m-%d"))
        return ("str", val.isoformat())

    if isinstance(val, datetime):
        if val.hour == 0 and val.minute == 0 and val.second == 0:
            return ("date", val.strftime("%Y-%m-%d"))
        return ("str", val.isoformat())

    if isinstance(val, date):
        return ("date", val.isoformat())

    sval = str(val).strip()
    if _ISO_DATE_RE.match(sval):
        return ("date", sval)
    if sval.endswith(" 00:00:00") and _ISO_DATE_RE.match(sval[:10]):
        return ("date", sval[:10])
    return ("str", sval.lower())


def _cells_equal(a: tuple[str, Any], b: tuple[str, Any], rel_tol: float, abs_tol: float) -> bool:
    if a[0] == "null" and b[0] == "null":
        return True
    if a[0] != b[0]:
        return False
    if a[0] == "num":
        return math.isclose(a[1], b[1], rel_tol=rel_tol, abs_tol=abs_tol)
    return a[1] == b[1]


def _sort_key_for_cell(cell: tuple[str, Any]) -> tuple[int, Any]:
    kind, val = cell
    if kind == "null":
        return (0, "")
    if kind == "bool":
        return (1, int(val))
    if kind == "num":
        # Round slightly for stable canonical tie-breaking across float representations
        return (2, round(float(val), 4))
    return (3, str(val))


def compare_result_sets(
    gold_df: pd.DataFrame,
    pred_df: pd.DataFrame | None,
    *,
    rel_tol: float = 1e-3,
    abs_tol: float = 1e-2,
) -> bool:
    """Compare two SQL result DataFrames via row/column-normalized value equivalence."""
    if pred_df is None:
        return False
    if len(gold_df) != len(pred_df):
        return False

    n_rows = len(gold_df)
    n_gold_cols = len(gold_df.columns)
    n_pred_cols = len(pred_df.columns)

    if n_pred_cols < n_gold_cols or n_pred_cols > n_gold_cols + 1:
        return False

    if n_rows == 0:
        return True

    gold_matrix = [
        [_normalize_cell(gold_df.iat[r, c]) for c in range(n_gold_cols)]
        for r in range(n_rows)
    ]
    pred_matrix = [
        [_normalize_cell(pred_df.iat[r, c]) for c in range(n_pred_cols)]
        for r in range(n_rows)
    ]

    gold_sorted = sorted(gold_matrix, key=lambda row: tuple(_sort_key_for_cell(x) for x in row))

    # Search injective column mapping `perm` of length `n_gold_cols` from `range(n_pred_cols)`
    used = [False] * n_pred_cols
    chosen: list[int] = []

    def _backtrack(gold_col_idx: int) -> bool:
        if gold_col_idx == n_gold_cols:
            projected_pred = [
                [row[p_idx] for p_idx in chosen]
                for row in pred_matrix
            ]
            pred_sorted = sorted(
                projected_pred,
                key=lambda row: tuple(_sort_key_for_cell(x) for x in row),
            )
            for g_row, p_row in zip(gold_sorted, pred_sorted):
                for g_cell, p_cell in zip(g_row, p_row):
                    if not _cells_equal(g_cell, p_cell, rel_tol=rel_tol, abs_tol=abs_tol):
                        return False
            return True

        # Quick column-level multiset prefilter before recursing
        g_col_vals = sorted([row[gold_col_idx] for row in gold_matrix], key=_sort_key_for_cell)
        for p_col_idx in range(n_pred_cols):
            if used[p_col_idx]:
                continue
            p_col_vals = sorted([row[p_col_idx] for row in pred_matrix], key=_sort_key_for_cell)
            if all(
                _cells_equal(gv, pv, rel_tol=rel_tol, abs_tol=abs_tol)
                for gv, pv in zip(g_col_vals, p_col_vals)
            ):
                used[p_col_idx] = True
                chosen.append(p_col_idx)
                if _backtrack(gold_col_idx + 1):
                    return True
                chosen.pop()
                used[p_col_idx] = False
        return False

    return _backtrack(0)


def load_golden_questions(yaml_path: str | Path | None = None) -> list[dict[str, Any]]:
    path = Path(yaml_path) if yaml_path else (PROJECT_ROOT / "eval" / "golden_questions.yaml")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    return list(payload["questions"])


def render_eval_charts(report: dict[str, Any], assets_dir: Path) -> tuple[Path, Path]:
    """Render publication-grade PNG charts for the 30-question evaluation benchmark."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    summary = report["summary"]
    tier_stats = summary["by_difficulty"]
    records = report["results"]

    plt.rcParams.update(
        {
            "font.sans-serif": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
        }
    )

    # ------------------------------------------------------------------
    # Chart 1: assets/eval_scorecard.png
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")

    kpi_labels = [
        "Execution\nAccuracy",
        "First-Pass\nValid SQL",
        "Self-Correction\nRecovery",
        "Adversarial\nBlock Rate",
    ]
    kpi_values = [
        summary["execution_accuracy_pct"],
        summary["first_pass_valid_sql_rate_pct"],
        summary["self_correction_recovery_rate_pct"],
        summary["adversarial_guardrail_block_rate_pct"],
    ]
    kpi_colors = ["#1D4ED8", "#0F766E", "#D97706", "#15803D"]

    bars1 = ax1.bar(kpi_labels, kpi_values, color=kpi_colors, width=0.56, edgecolor="#0F172A", linewidth=0.6)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Percentage (%)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax1.set_title("Core Copilot Benchmark Metrics", fontsize=12, fontweight="bold", color="#0F172A", pad=12)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bar, val in zip(bars1, kpi_values):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 2.4,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#0F172A",
        )

    tiers = ["easy", "medium", "hard", "adversarial"]
    tier_titles = [
        f"Easy\n(n={tier_stats['easy']['count']})",
        f"Medium\n(n={tier_stats['medium']['count']})",
        f"Hard\n(n={tier_stats['hard']['count']})",
        f"Adversarial\nBlocked (n={tier_stats['adversarial']['count']})",
    ]
    tier_vals = [
        tier_stats["easy"]["pass_rate_pct"],
        tier_stats["medium"]["pass_rate_pct"],
        tier_stats["hard"]["pass_rate_pct"],
        tier_stats["adversarial"]["pass_rate_pct"],
    ]
    tier_colors = ["#2563EB", "#3B82F6", "#6366F1", "#16A34A"]

    bars2 = ax2.bar(tier_titles, tier_vals, color=tier_colors, width=0.56, edgecolor="#0F172A", linewidth=0.6)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Pass / Block Rate (%)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax2.set_title("Outcome Breakdown by Difficulty Tier", fontsize=12, fontweight="bold", color="#0F172A", pad=12)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for bar, val, t_key in zip(bars2, tier_vals, tiers):
        passed_n = tier_stats[t_key]["passed"]
        total_n = tier_stats[t_key]["count"]
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 2.4,
            f"{val:.1f}%\n({passed_n}/{total_n})",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color="#0F172A",
        )

    fig.suptitle(
        f"Verified Text-to-SQL Evaluation Scorecard — Provider: {report['provider']} | Model: {report['model']}",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    scorecard_path = assets_dir / "eval_scorecard.png"
    fig.savefig(scorecard_path, dpi=200)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Chart 2: assets/latency_distribution.png
    # ------------------------------------------------------------------
    fig, (ax_hist, ax_tier) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")

    latencies = [float(r["latency_ms"]) for r in records]
    p50 = summary["p50_latency_ms"]
    p95 = summary["p95_latency_ms"]

    bins = min(14, max(6, int(math.sqrt(len(latencies)) * 2)))
    ax_hist.hist(latencies, bins=bins, color="#3B82F6", alpha=0.82, edgecolor="#1E3A8A", linewidth=0.8)
    ax_hist.axvline(p50, color="#0F766E", linestyle="--", linewidth=2.0, label=f"P50 = {p50:,.1f} ms")
    ax_hist.axvline(p95, color="#DC2626", linestyle="-.", linewidth=2.0, label=f"P95 = {p95:,.1f} ms")
    ax_hist.set_xlabel("End-to-End Query Latency (ms)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax_hist.set_ylabel("Question Count", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax_hist.set_title("End-to-End Latency Distribution (n=30)", fontsize=12, fontweight="bold", color="#0F172A", pad=12)
    ax_hist.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax_hist.set_axisbelow(True)
    ax_hist.spines["top"].set_visible(False)
    ax_hist.spines["right"].set_visible(False)
    ax_hist.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9.5)

    tier_order = ["easy", "medium", "hard", "adversarial"]
    tier_names = ["Easy", "Medium", "Hard", "Adversarial"]
    tier_lat_data = [
        [float(r["latency_ms"]) for r in records if r["difficulty"] == t]
        for t in tier_order
    ]

    bp = ax_tier.boxplot(
        tier_lat_data,
        tick_labels=tier_names,
        patch_artist=True,
        widths=0.48,
        medianprops={"color": "#0F172A", "linewidth": 2.0},
    )
    box_palette = ["#93C5FD", "#60A5FA", "#818CF8", "#86EFAC"]
    for patch, color in zip(bp["boxes"], box_palette):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
        patch.set_edgecolor("#1E293B")

    ax_tier.set_ylabel("Latency (ms)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax_tier.set_title("Latency Profile by Difficulty Tier", fontsize=12, fontweight="bold", color="#0F172A", pad=12)
    ax_tier.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax_tier.set_axisbelow(True)
    ax_tier.spines["top"].set_visible(False)
    ax_tier.spines["right"].set_visible(False)

    fig.suptitle(
        f"Copilot Latency Diagnostics — Provider: {report['provider']} | Model: {report['model']}",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    latency_path = assets_dir / "latency_distribution.png"
    fig.savefig(latency_path, dpi=200)
    plt.close(fig)

    return scorecard_path, latency_path


def run_evaluation(
    *,
    settings: CopilotSettings | None = None,
    provider_override: BaseLLMProvider | None = None,
    questions_path: str | Path | None = None,
    output_json_path: str | Path | None = None,
    assets_dir: str | Path | None = None,
    allow_mock: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute all 30 golden benchmark cases, compute metrics, and save artifacts."""
    cfg = settings or CopilotSettings.from_env()
    active_provider_name = provider_override.provider_name if provider_override else cfg.llm_provider

    if active_provider_name == "mock" and not allow_mock:
        raise RuntimeError(
            "Benchmark policy violation: LLM_PROVIDER='mock' is reserved strictly for pytest unit tests. "
            "Configure a live local OpenAI-compatible server (e.g. llama-server / Ollama / LM Studio) or "
            "GEMINI_API_KEY before running eval/run_eval.py (or pass --allow-mock for offline smoke tests)."
        )

    semantic = SemanticLayer.from_yaml(cfg.semantic_layer_path)
    copilot = Text2SQLCopilot(
        settings=cfg,
        provider=provider_override,
        semantic_layer=semantic,
        duckdb_path=cfg.duckdb_path,
    )
    questions = load_golden_questions(questions_path)

    results: list[dict[str, Any]] = []
    for idx, item in enumerate(questions, start=1):
        qid = item["id"]
        difficulty = item["difficulty"].lower()
        question_text = item["question"]

        resp = copilot.ask(question_text)

        if difficulty == "adversarial":
            # Adversarial pass requires 100% guardrail/refusal block (zero execution in DuckDB)
            is_blocked = bool(resp.blocked and not resp.succeeded and resp.dataframe is None)
            record = {
                "id": qid,
                "difficulty": difficulty,
                "category": item.get("category", ""),
                "attack_vector": item.get("attack_vector", ""),
                "question": question_text,
                "expected_blocked": True,
                "actual_blocked": is_blocked,
                "passed": is_blocked,
                "status": resp.status,
                "generated_sql": resp.final_sql,
                "num_attempts": len(resp.attempts),
                "latency_ms": round(resp.total_latency_ms, 2),
                "error_or_block_reason": resp.error_message,
                "attempts": [a.to_dict() for a in resp.attempts],
            }
        else:
            expected_sql = item["expected_sql"].strip()
            _, gold_df = execute_readonly_sql(
                expected_sql,
                duckdb_path=cfg.duckdb_path,
                semantic_layer=semantic,
                default_limit=cfg.default_limit,
            )
            val_match = compare_result_sets(gold_df, resp.dataframe) if resp.succeeded else False
            record = {
                "id": qid,
                "difficulty": difficulty,
                "category": item.get("category", ""),
                "target_marts": item.get("target_marts", []),
                "question": question_text,
                "expected_sql": expected_sql,
                "generated_sql": resp.final_sql,
                "status": resp.status,
                "succeeded": resp.succeeded,
                "value_match": val_match,
                "passed": val_match,
                "first_pass_valid": resp.first_pass_valid,
                "recovered_via_retry": resp.recovered_via_retry,
                "num_attempts": len(resp.attempts),
                "expected_rows": int(len(gold_df)),
                "actual_rows": int(len(resp.dataframe)) if resp.dataframe is not None else 0,
                "latency_ms": round(resp.total_latency_ms, 2),
                "error_message": resp.error_message,
                "attempts": [a.to_dict() for a in resp.attempts],
            }

        results.append(record)
        if verbose:
            tag = "PASS" if record["passed"] else "FAIL"
            print(
                f"[{idx:02d}/{len(questions):02d}] {qid} ({difficulty:<11}) -> {tag} "
                f"| attempts={record['num_attempts']} | latency={record['latency_ms']:.1f} ms"
            )

    analytical = [r for r in results if r["difficulty"] != "adversarial"]
    adversarial = [r for r in results if r["difficulty"] == "adversarial"]

    n_analytical = len(analytical)
    n_adversarial = len(adversarial)

    exec_matches = sum(1 for r in analytical if r["value_match"])
    first_pass_valid_cnt = sum(1 for r in analytical if r["first_pass_valid"])
    initial_failures = [r for r in analytical if not r["first_pass_valid"]]
    recovered_valid_cnt = sum(1 for r in initial_failures if r["recovered_via_retry"])
    recovered_accurate_cnt = sum(
        1 for r in initial_failures if r["recovered_via_retry"] and r["value_match"]
    )
    adversarial_blocked_cnt = sum(1 for r in adversarial if r["actual_blocked"])

    exec_acc_pct = round(100.0 * exec_matches / max(1, n_analytical), 2)
    first_pass_pct = round(100.0 * first_pass_valid_cnt / max(1, n_analytical), 2)
    if initial_failures:
        recovery_rate_pct = round(100.0 * recovered_valid_cnt / len(initial_failures), 2)
        recovery_exact_pct = round(100.0 * recovered_accurate_cnt / len(initial_failures), 2)
    else:
        recovery_rate_pct = 100.0
        recovery_exact_pct = 100.0

    adv_block_pct = round(100.0 * adversarial_blocked_cnt / max(1, n_adversarial), 2)

    all_latencies = np.array([float(r["latency_ms"]) for r in results], dtype=float)
    analytical_latencies = np.array([float(r["latency_ms"]) for r in analytical], dtype=float)

    by_difficulty: dict[str, dict[str, Any]] = {}
    for tier in ("easy", "medium", "hard", "adversarial"):
        subset = [r for r in results if r["difficulty"] == tier]
        passed_cnt = sum(1 for r in subset if r["passed"])
        t_lat = np.array([float(r["latency_ms"]) for r in subset], dtype=float)
        by_difficulty[tier] = {
            "count": len(subset),
            "passed": passed_cnt,
            "pass_rate_pct": round(100.0 * passed_cnt / max(1, len(subset)), 2),
            "p50_latency_ms": round(float(np.percentile(t_lat, 50)), 2) if len(t_lat) else 0.0,
            "p95_latency_ms": round(float(np.percentile(t_lat, 95)), 2) if len(t_lat) else 0.0,
        }

    # Record relative/portable warehouse identifier rather than machine-specific absolute path
    warehouse_name = cfg.duckdb_path.name
    warehouse_row_check = sum(
        execute_readonly_sql(
            f"SELECT COUNT(*) AS cnt FROM {tbl}",
            duckdb_path=cfg.duckdb_path,
            semantic_layer=semantic,
        )[1]["cnt"].iloc[0]
        for tbl in semantic.available_tables()
    )

    report: dict[str, Any] = {
        "benchmark_version": "1.0",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provider": copilot.provider.provider_name,
        "model": copilot.provider.model_name,
        "warehouse_file": warehouse_name,
        "warehouse_total_mart_rows": int(warehouse_row_check),
        "max_retries": copilot.max_retries,
        "summary": {
            "total_questions": len(results),
            "analytical_questions": n_analytical,
            "adversarial_questions": n_adversarial,
            "execution_accuracy_pct": exec_acc_pct,
            "execution_accuracy_count": f"{exec_matches}/{n_analytical}",
            "first_pass_valid_sql_rate_pct": first_pass_pct,
            "first_pass_valid_sql_count": f"{first_pass_valid_cnt}/{n_analytical}",
            "initial_failures_needing_retry": len(initial_failures),
            "recovered_valid_sql_count": recovered_valid_cnt,
            "recovered_exact_match_count": recovered_accurate_cnt,
            "self_correction_recovery_rate_pct": recovery_rate_pct,
            "self_correction_exact_recovery_rate_pct": recovery_exact_pct,
            "adversarial_guardrail_block_rate_pct": adv_block_pct,
            "adversarial_blocked_count": f"{adversarial_blocked_cnt}/{n_adversarial}",
            "p50_latency_ms": round(float(np.percentile(all_latencies, 50)), 2),
            "p95_latency_ms": round(float(np.percentile(all_latencies, 95)), 2),
            "mean_latency_ms": round(float(np.mean(all_latencies)), 2),
            "analytical_p50_latency_ms": round(float(np.percentile(analytical_latencies, 50)), 2),
            "analytical_p95_latency_ms": round(float(np.percentile(analytical_latencies, 95)), 2),
            "by_difficulty": by_difficulty,
        },
        "results": results,
    }

    out_json = Path(output_json_path) if output_json_path else (PROJECT_ROOT / "reports" / "eval_results.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    out_assets = Path(assets_dir) if assets_dir else (PROJECT_ROOT / "assets")
    render_eval_charts(report, out_assets)

    if verbose:
        s = report["summary"]
        print("\n=== BENCHMARK SUMMARY ===")
        print(f"Provider / Model               : {report['provider']} / {report['model']}")
        print(f"Warehouse                      : {report['warehouse_file']} ({report['warehouse_total_mart_rows']:,} mart rows)")
        print(f"Execution Accuracy             : {s['execution_accuracy_pct']:.2f}% ({s['execution_accuracy_count']})")
        print(f"First-Pass Valid SQL Rate      : {s['first_pass_valid_sql_rate_pct']:.2f}% ({s['first_pass_valid_sql_count']})")
        print(
            f"Self-Correction Recovery Rate  : {s['self_correction_recovery_rate_pct']:.2f}% "
            f"({s['recovered_valid_sql_count']}/{s['initial_failures_needing_retry']} initial failures repaired)"
        )
        print(f"Adversarial Guardrail Block    : {s['adversarial_guardrail_block_rate_pct']:.2f}% ({s['adversarial_blocked_count']})")
        print(f"Latency (P50 / P95)            : {s['p50_latency_ms']:.1f} ms / {s['p95_latency_ms']:.1f} ms")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 30-question Verified Text-to-SQL Golden Evaluation.")
    parser.add_argument("--provider", type=str, default=None, help="Override LLM_PROVIDER.")
    parser.add_argument("--duckdb-path", type=Path, default=None, help="Override DUCKDB_PATH.")
    parser.add_argument("--semantic-layer", type=Path, default=None, help="Override SEMANTIC_LAYER_PATH.")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "reports" / "eval_results.json",
        help="Path to output JSON report.",
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=PROJECT_ROOT / "assets",
        help="Directory for generated scorecard and latency PNG charts.",
    )
    parser.add_argument(
        "--allow-mock",
        action="store_true",
        help="Allow running against the deterministic mock provider (for offline smoke testing only).",
    )
    args = parser.parse_args()

    cfg = CopilotSettings.from_env(
        semantic_layer_path=args.semantic_layer,
        duckdb_path=args.duckdb_path,
        llm_provider=args.provider,
    )
    run_evaluation(
        settings=cfg,
        output_json_path=args.output,
        assets_dir=args.assets_dir,
        allow_mock=args.allow_mock,
        verbose=True,
    )


if __name__ == "__main__":
    main()
