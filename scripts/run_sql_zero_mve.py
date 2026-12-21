"""Automated Go/No-Go MVE Adjudicator for SQL-Zero Enterprise Task Synthesis (Phase 4).

Evaluates the pre-registered acceptance gates defined in
docs/experiments/sql_zero_enterprise_mve.md:
- Gate M1: Synthesis Yield (>=500 tasks, >=25 DBs), Diversity (uniqueness>=0.70, complex>=0.30),
           and Gold-Subgraph DDL Fit (100% <= 2,500 tokens).
- Gate M2: Spider 2.0-SQLite Enterprise Lift (EX >= 6.0% and VA >= 65.0%, vs 2.96% EX / 64.44% VA).
- Gate M3: Spider 1.0 Dev Retention (TS >= 68.50%, vs 70.02% Phase 5B baseline).
- Gate M4: Zero-Budget Evaluation Micro-Harness Golden Regression Gate (35/35 in < 3.0s).

Usage:
    python scripts/run_sql_zero_mve.py
    make evaluate-sql-zero-mve
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ask_the_database.evaluation import ZeroBudgetHarness

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("sql_zero_mve")


def _extract_benchmark_metrics(path: Path) -> dict[str, Any] | None:
    """Load nested Spider 1.0 / Spider 2.0 evaluation JSON metrics if file exists."""
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        return None
    if "spider2_sqlite" in data and isinstance(data["spider2_sqlite"], dict):
        return data["spider2_sqlite"]
    if "spider" in data and isinstance(data["spider"], dict):
        return data["spider"]
    first_val = next(iter(data.values()), None)
    return first_val if isinstance(first_val, dict) else data


def _resolve_first_existing(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.is_file():
            return p
    return None


def run_golden_smoke_gate(max_latency_seconds: float = 3.0) -> dict[str, Any]:
    """Run live Zero-Budget Evaluation Micro-Harness on all 35 golden cases."""
    harness = ZeroBudgetHarness()
    t0 = time.perf_counter()
    summary = harness.evaluate_golden()
    elapsed_s = time.perf_counter() - t0
    passed = (
        summary.total_cases > 0
        and summary.passed_cases == summary.total_cases
        and elapsed_s < max_latency_seconds
    )
    pass_rate_pct = (
        round((summary.passed_cases / summary.total_cases) * 100.0, 2)
        if summary.total_cases > 0
        else 0.0
    )
    return {
        "gate": "M4",
        "name": "Zero-Budget Golden Regression Gate",
        "total_cases": summary.total_cases,
        "passed_cases": summary.passed_cases,
        "pass_rate_pct": pass_rate_pct,
        "elapsed_seconds": round(elapsed_s, 4),
        "threshold": f"100% pass ({summary.total_cases}/{summary.total_cases}) in < {max_latency_seconds}s",
        "passed": passed,
    }


def adjudicate_sql_zero_mve(
    synthesis_summary_path: str | Path = "results/enterprise_synthesis_summary.json",
    spider2_eval_path: str | Path = "results/eval_spider2_enterprise_grpd.json",
    spider1_eval_path: str | Path = "results/eval_spider1_enterprise_grpd.json",
    output_json: str | Path = "results/sql_zero_mve_adjudication.json",
    output_md: str | Path = "results/sql_zero_mve_report.md",
    min_admitted_tasks: int = 500,
    min_databases_covered: int = 25,
    min_uniqueness_ratio: float = 0.70,
    min_complex_ratio: float = 0.30,
    min_spider2_ex: float = 6.0,
    min_spider2_va: float = 65.0,
    min_spider1_ts: float = 68.50,
    run_smoke_gate: bool = True,
) -> dict[str, Any]:
    """Adjudicate Gates M1-M4 for SQL-Zero Enterprise Task Synthesis MVE."""
    now_iso = datetime.now(UTC).isoformat()
    gates: dict[str, dict[str, Any]] = {}
    missing_artifacts: list[str] = []

    # --- Gate M1: Synthesis Yield, Diversity & DDL Fit ---
    synth_path = Path(synthesis_summary_path)
    if synth_path.is_file():
        synth = json.loads(synth_path.read_text(encoding="utf-8"))
        admitted = int(synth.get("admitted_tasks", 0))
        dbs_cov = int(synth.get("databases_covered", 0))
        uniq = float(synth.get("template_uniqueness_ratio", 0.0))
        comp = float(synth.get("complex_query_ratio", 0.0))
        ddl_ok = float(synth.get("ddl_within_budget_ratio", 0.0))
        m1_passed = (
            admitted >= min_admitted_tasks
            and dbs_cov >= min_databases_covered
            and uniq >= min_uniqueness_ratio
            and comp >= min_complex_ratio
            and ddl_ok >= 1.0
        )
        gates["M1_synthesis_quality"] = {
            "gate": "M1",
            "name": "Enterprise Synthesis Yield, Diversity & DDL Fit",
            "admitted_tasks": admitted,
            "databases_covered": dbs_cov,
            "template_uniqueness_ratio": uniq,
            "complex_query_ratio": comp,
            "ddl_within_budget_ratio": ddl_ok,
            "thresholds": {
                "admitted_tasks": f">= {min_admitted_tasks}",
                "databases_covered": f">= {min_databases_covered}",
                "template_uniqueness_ratio": f">= {min_uniqueness_ratio}",
                "complex_query_ratio": f">= {min_complex_ratio}",
                "ddl_within_budget_ratio": "== 1.0",
            },
            "passed": m1_passed,
            "available": True,
        }
    else:
        missing_artifacts.append(str(synth_path))
        gates["M1_synthesis_quality"] = {
            "gate": "M1",
            "name": "Enterprise Synthesis Yield, Diversity & DDL Fit",
            "passed": False,
            "available": False,
            "reason": f"Missing {synth_path}",
        }

    # --- Gate M2: Spider 2.0-SQLite Enterprise Lift ---
    sp2_primary = Path(spider2_eval_path)
    sp2_resolved = _resolve_first_existing(
        [
            sp2_primary,
            Path("results/eval_spider2_sqlite") / sp2_primary.name,
        ]
    )
    sp2_metrics = _extract_benchmark_metrics(sp2_resolved) if sp2_resolved else None
    if sp2_metrics is not None:
        sp2_ex = float(sp2_metrics.get("execution_accuracy_ex", 0.0))
        sp2_va = float(sp2_metrics.get("valid_execution_rate_va", 0.0))
        m2_passed = sp2_ex >= min_spider2_ex and sp2_va >= min_spider2_va
        gates["M2_spider2_enterprise_lift"] = {
            "gate": "M2",
            "name": "Spider 2.0-SQLite Enterprise Lift (N=135)",
            "execution_accuracy_ex": sp2_ex,
            "valid_execution_rate_va": sp2_va,
            "baseline_ex": 2.96,
            "baseline_va": 64.44,
            "thresholds": {"ex": f">= {min_spider2_ex}%", "va": f">= {min_spider2_va}%"},
            "source_file": str(sp2_resolved),
            "passed": m2_passed,
            "available": True,
        }
    else:
        missing_artifacts.append(str(sp2_primary))
        gates["M2_spider2_enterprise_lift"] = {
            "gate": "M2",
            "name": "Spider 2.0-SQLite Enterprise Lift (N=135)",
            "passed": False,
            "available": False,
            "reason": f"Missing {sp2_primary}",
        }

    # --- Gate M3: Zero Catastrophic Forgetting on Spider 1.0 Dev ---
    sp1_path = Path(spider1_eval_path)
    sp1_metrics = _extract_benchmark_metrics(sp1_path)
    if sp1_metrics is not None:
        sp1_ts = float(sp1_metrics.get("test_suite_accuracy_ts", 0.0))
        sp1_ex = float(sp1_metrics.get("execution_accuracy_ex", 0.0))
        m3_passed = sp1_ts >= min_spider1_ts
        gates["M3_spider1_retention"] = {
            "gate": "M3",
            "name": "Spider 1.0 Dev Transfer Retention (N=1,034)",
            "test_suite_accuracy_ts": sp1_ts,
            "execution_accuracy_ex": sp1_ex,
            "baseline_ts": 70.02,
            "delta_vs_baseline_pp": round(sp1_ts - 70.02, 2),
            "thresholds": {"ts": f">= {min_spider1_ts}%"},
            "source_file": str(sp1_path),
            "passed": m3_passed,
            "available": True,
        }
    else:
        missing_artifacts.append(str(sp1_path))
        gates["M3_spider1_retention"] = {
            "gate": "M3",
            "name": "Spider 1.0 Dev Transfer Retention (N=1,034)",
            "passed": False,
            "available": False,
            "reason": f"Missing {sp1_path}",
        }

    # --- Gate M4: Sub-Second Golden Regression Gate ---
    if run_smoke_gate:
        m4_res = run_golden_smoke_gate()
        m4_res["available"] = True
        gates["M4_zero_budget_smoke"] = m4_res
    else:
        gates["M4_zero_budget_smoke"] = {
            "gate": "M4",
            "name": "Zero-Budget Golden Regression Gate",
            "passed": True,
            "available": False,
            "reason": "skipped_by_flag",
        }

    # --- Overall Decision Rule ---
    if missing_artifacts:
        verdict = "INCOMPLETE"
    elif all(g["passed"] for g in gates.values()):
        verdict = "GO"
    else:
        sp2_va_val = float(
            gates["M2_spider2_enterprise_lift"].get("valid_execution_rate_va", 100.0)
        )
        sp1_ts_val = float(gates["M3_spider1_retention"].get("test_suite_accuracy_ts", 100.0))
        verdict = "NO_GO" if sp2_va_val < 60.0 and sp1_ts_val < 66.0 else "ITERATE"

    result: dict[str, Any] = {
        "timestamp": now_iso,
        "experiment": "SQL-Zero Enterprise Task Synthesis & Iterative Privileged GRPD MVE",
        "verdict": verdict,
        "missing_artifacts": missing_artifacts,
        "gates": gates,
    }

    out_json = Path(output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    # Render concise Markdown adjudication report
    md_lines = [
        "# SQL-Zero Enterprise MVE Adjudication Report",
        "",
        f"**Generated**: {now_iso}  ",
        f"**Overall Verdict**: **`{verdict}`**  ",
        "",
        "| Gate | Objective | Status | Details |",
        "| :---: | :--- | :---: | :--- |",
    ]
    for g in gates.values():
        status_str = (
            "**PASSED**"
            if g["passed"]
            else ("PENDING" if not g.get("available", True) else "**FAILED**")
        )
        if g["gate"] == "M1" and g.get("available"):
            detail = (
                f"tasks={g['admitted_tasks']}, DBs={g['databases_covered']}, "
                f"uniq={g['template_uniqueness_ratio']:.2f}, complex={g['complex_query_ratio']:.2f}, "
                f"DDL_fit={g['ddl_within_budget_ratio']:.2f}"
            )
        elif g["gate"] == "M2" and g.get("available"):
            detail = f"EX={g['execution_accuracy_ex']:.2f}% (vs 2.96%), VA={g['valid_execution_rate_va']:.2f}% (vs 64.44%)"
        elif g["gate"] == "M3" and g.get("available"):
            detail = f"TS={g['test_suite_accuracy_ts']:.2f}% ({g['delta_vs_baseline_pp']:+.2f} pp vs 70.02%)"
        elif g["gate"] == "M4" and g.get("available"):
            detail = f"{g['passed_cases']}/{g['total_cases']} ({g['pass_rate_pct']:.1f}%) in {g['elapsed_seconds'] * 1000:.1f} ms"
        else:
            detail = str(g.get("reason", "N/A"))
        md_lines.append(f"| **{g['gate']}** | {g['name']} | {status_str} | {detail} |")

    out_md = Path(output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    logger.info("SQL-Zero Enterprise MVE Adjudication Verdict: %s", verdict)
    logger.info("Saved JSON summary to %s and Markdown report to %s", out_json, out_md)
    return result


def main() -> None:
    """CLI entrypoint for SQL-Zero Enterprise MVE adjudication."""
    parser = argparse.ArgumentParser(
        description="Adjudicate SQL-Zero Enterprise Task Synthesis MVE acceptance gates (M1-M4)."
    )
    parser.add_argument(
        "--synthesis-summary",
        type=Path,
        default=Path("results/enterprise_synthesis_summary.json"),
    )
    parser.add_argument(
        "--spider2-eval",
        type=Path,
        default=Path("results/eval_spider2_enterprise_grpd.json"),
    )
    parser.add_argument(
        "--spider1-eval",
        type=Path,
        default=Path("results/eval_spider1_enterprise_grpd.json"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("results/sql_zero_mve_adjudication.json"),
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path("results/sql_zero_mve_report.md"),
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        default=False,
        help="Exit non-zero unless MVE verdict is GO.",
    )
    args = parser.parse_args()

    result = adjudicate_sql_zero_mve(
        synthesis_summary_path=args.synthesis_summary,
        spider2_eval_path=args.spider2_eval,
        spider1_eval_path=args.spider1_eval,
        output_json=args.output_json,
        output_md=args.output_md,
    )
    if args.strict and result["verdict"] != "GO":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
