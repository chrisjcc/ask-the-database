"""Integration tests for Phase 4 SQL-Zero Enterprise MVE Adjudicator (Gates M1-M4)."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.run_sql_zero_mve import adjudicate_sql_zero_mve


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_sql_zero_mve_adjudicator_go_verdict(tmp_path: Path) -> None:
    """Verify GO verdict when all M1-M4 gates meet pre-registered thresholds."""
    synth_p = tmp_path / "enterprise_synthesis_summary.json"
    sp2_p = tmp_path / "eval_spider2_enterprise_grpd.json"
    sp1_p = tmp_path / "eval_spider1_enterprise_grpd.json"

    _write_json(
        synth_p,
        {
            "admitted_tasks": 620,
            "databases_covered": 34,
            "template_uniqueness_ratio": 0.82,
            "complex_query_ratio": 0.65,
            "ddl_within_budget_ratio": 1.0,
        },
    )
    _write_json(
        sp2_p,
        {
            "spider2_sqlite": {
                "total_samples": 135,
                "test_suite_accuracy_ts": 7.41,
                "execution_accuracy_ex": 7.41,
                "valid_execution_rate_va": 71.11,
            }
        },
    )
    _write_json(
        sp1_p,
        {
            "spider": {
                "total_samples": 1034,
                "test_suite_accuracy_ts": 69.63,
                "execution_accuracy_ex": 73.50,
            }
        },
    )

    out_json = tmp_path / "adjudication.json"
    out_md = tmp_path / "report.md"
    res = adjudicate_sql_zero_mve(
        synthesis_summary_path=synth_p,
        spider2_eval_path=sp2_p,
        spider1_eval_path=sp1_p,
        output_json=out_json,
        output_md=out_md,
        run_smoke_gate=True,
    )

    assert res["verdict"] == "GO"
    assert res["gates"]["M1_synthesis_quality"]["passed"] is True
    assert res["gates"]["M2_spider2_enterprise_lift"]["passed"] is True
    assert res["gates"]["M3_spider1_retention"]["passed"] is True
    assert res["gates"]["M4_zero_budget_smoke"]["passed"] is True
    assert res["gates"]["M4_zero_budget_smoke"]["passed_cases"] == 35
    assert out_json.is_file()
    assert "**`GO`**" in out_md.read_text(encoding="utf-8")


def test_sql_zero_mve_adjudicator_iterate_and_nogo_and_incomplete(tmp_path: Path) -> None:
    """Verify ITERATE, NO_GO, and INCOMPLETE decision rules behave strictly as specified."""
    # 1. INCOMPLETE when artifacts missing
    inc = adjudicate_sql_zero_mve(
        synthesis_summary_path=tmp_path / "missing1.json",
        spider2_eval_path=tmp_path / "missing2.json",
        spider1_eval_path=tmp_path / "missing3.json",
        output_json=tmp_path / "inc.json",
        output_md=tmp_path / "inc.md",
        run_smoke_gate=False,
    )
    assert inc["verdict"] == "INCOMPLETE"
    assert len(inc["missing_artifacts"]) == 3

    # 2. ITERATE when M1 & M3 pass but M2 EX < 6.0% (while VA remains >= 60%)
    synth_p = tmp_path / "synth.json"
    sp2_p = tmp_path / "sp2.json"
    sp1_p = tmp_path / "sp1.json"
    _write_json(
        synth_p,
        {
            "admitted_tasks": 550,
            "databases_covered": 30,
            "template_uniqueness_ratio": 0.78,
            "complex_query_ratio": 0.55,
            "ddl_within_budget_ratio": 1.0,
        },
    )
    _write_json(
        sp2_p,
        {"spider2_sqlite": {"execution_accuracy_ex": 4.44, "valid_execution_rate_va": 68.15}},
    )
    _write_json(
        sp1_p,
        {"spider": {"test_suite_accuracy_ts": 69.25, "execution_accuracy_ex": 73.11}},
    )
    it_res = adjudicate_sql_zero_mve(
        synthesis_summary_path=synth_p,
        spider2_eval_path=sp2_p,
        spider1_eval_path=sp1_p,
        output_json=tmp_path / "it.json",
        output_md=tmp_path / "it.md",
        run_smoke_gate=False,
    )
    assert it_res["verdict"] == "ITERATE"
    assert it_res["gates"]["M2_spider2_enterprise_lift"]["passed"] is False

    # 3. NO_GO when both Spider 2.0 VA < 60% and Spider 1.0 TS < 66%
    _write_json(
        sp2_p,
        {"spider2_sqlite": {"execution_accuracy_ex": 1.48, "valid_execution_rate_va": 52.0}},
    )
    _write_json(
        sp1_p,
        {"spider": {"test_suite_accuracy_ts": 63.50, "execution_accuracy_ex": 67.10}},
    )
    nogo = adjudicate_sql_zero_mve(
        synthesis_summary_path=synth_p,
        spider2_eval_path=sp2_p,
        spider1_eval_path=sp1_p,
        output_json=tmp_path / "nogo.json",
        output_md=tmp_path / "nogo.md",
        run_smoke_gate=False,
    )
    assert nogo["verdict"] == "NO_GO"
