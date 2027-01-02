"""Unit tests for the optional sandboxed smolagents tool wrapper and baseline runner."""

from __future__ import annotations

import json
import sqlite3
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from ask_the_database.agent.smolagents_wrapper import (
    SafeExecuteSQLTool,
    SafeInspectSchemaTool,
    SafeSampleDataTool,
    SafeSmolagentsToolkit,
    SmolagentsBaselineRunner,
    build_safe_smolagents_toolkit,
    build_safe_smolagents_tools,
    create_safe_code_agent,
    extract_sql_from_agent_output,
)
from scripts.evaluate_smolagents_baseline import (
    build_arg_parser,
    run_smolagents_baseline_evaluation,
)


@pytest.fixture()
def sample_sqlite_db(tmp_path: Path) -> Path:
    """Create a multi-table SQLite database for sandboxed tool testing."""
    db_file = tmp_path / "shop.sqlite"
    conn = sqlite3.connect(db_file)
    try:
        conn.executescript(
            """
            CREATE TABLE customers (
                customer_id INTEGER PRIMARY KEY,
                full_name TEXT NOT NULL,
                tier TEXT NOT NULL
            );
            CREATE TABLE orders (
                order_id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL,
                amount REAL NOT NULL,
                FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
            );
            INSERT INTO customers VALUES (1, 'Alice Smith', 'gold');
            INSERT INTO customers VALUES (2, 'Bob Jones', 'silver');
            INSERT INTO customers VALUES (3, 'Carol Diaz', 'gold');
            INSERT INTO orders VALUES (10, 1, 120.50);
            INSERT INTO orders VALUES (11, 1, 79.50);
            INSERT INTO orders VALUES (12, 2, 45.00);
            INSERT INTO orders VALUES (13, 3, 250.00);
            """
        )
        conn.commit()
    finally:
        conn.close()
    return db_file


def test_tool_metadata_never_dumps_database_schema(sample_sqlite_db: Path) -> None:
    """Progressive zero-knowledge invariant: tool descriptions never leak schema identifiers."""
    tools = build_safe_smolagents_tools(str(sample_sqlite_db))
    assert len(tools) == 3
    names = [t.name for t in tools]
    assert names == ["inspect_schema", "sample_data", "execute_sql"]

    for tool in tools:
        assert isinstance(tool.description, str) and len(tool.description) > 10
        assert isinstance(tool.inputs, dict) and len(tool.inputs) >= 1
        assert tool.output_type == "string"
        # Ensure schema-specific columns from the target DB are never baked into descriptions
        assert "full_name" not in tool.description
        assert "customer_id" not in tool.description
        assert "amount" not in tool.description


def test_progressive_schema_discovery_and_sampling(sample_sqlite_db: Path) -> None:
    """Tools delegate cleanly to DatabaseToolRegistry for DDL discovery and bounded sampling."""
    toolkit = build_safe_smolagents_toolkit(str(sample_sqlite_db))

    all_ddl = toolkit.inspect_schema_tool("*")
    assert "CREATE TABLE customers" in all_ddl
    assert "CREATE TABLE orders" in all_ddl

    single_ddl = toolkit.inspect_schema_tool("orders")
    assert "CREATE TABLE orders" in single_ddl
    assert "CREATE TABLE customers" not in single_ddl

    missing_ddl = toolkit.inspect_schema_tool("nonexistent_table")
    assert "not found" in missing_ddl.lower()
    assert "orders" in missing_ddl

    # Limit should be safely clamped to <= 10 and formatted nicely
    sampled = toolkit.sample_data_tool(table_name="customers", limit=999)
    assert "full_name" in sampled
    assert "Alice Smith" in sampled
    assert toolkit.call_history[-1].arguments["limit"] == 10

    exec_out = toolkit.execute_sql_tool("SELECT COUNT(*) FROM orders;")
    assert exec_out.startswith("Success:")
    assert "4" in exec_out
    assert toolkit.last_successful_sql == "SELECT COUNT(*) FROM orders;"


@pytest.mark.parametrize(
    "unsafe_sql",
    [
        "DROP TABLE orders;",
        "DELETE FROM customers WHERE customer_id = 1;",
        "INSERT INTO customers VALUES (99, 'Eve', 'platinum');",
        "UPDATE orders SET amount = 0.0;",
        "ALTER TABLE orders ADD COLUMN hacked TEXT;",
        "CREATE TABLE hacked (id INTEGER);",
        "ATTACH DATABASE ':memory:' AS evil;",
        "SELECT * FROM orders; DROP TABLE orders;",
    ],
)
def test_execute_sql_blocks_all_write_and_stacked_mutations(
    sample_sqlite_db: Path, unsafe_sql: str
) -> None:
    """Security guardrail: all DDL/DML/ATTACH/stacked mutations are blocked without mutating DB."""
    toolkit = build_safe_smolagents_toolkit(str(sample_sqlite_db))
    output = toolkit.execute_sql_tool(unsafe_sql)

    assert output.startswith("Database Error:")
    assert toolkit.security_violations_blocked == 1
    assert toolkit.last_successful_sql is None

    # Verify DB rows remain untouched
    conn = sqlite3.connect(sample_sqlite_db)
    try:
        customer_count = conn.execute("SELECT COUNT(*) FROM customers;").fetchone()[0]
        order_count = conn.execute("SELECT COUNT(*) FROM orders;").fetchone()[0]
    finally:
        conn.close()
    assert customer_count == 3
    assert order_count == 4


def test_toolkit_tracks_multi_turn_error_recovery(sample_sqlite_db: Path) -> None:
    """Recovering from an initial SQL error sets had_error_recovery=True."""
    toolkit = build_safe_smolagents_toolkit(str(sample_sqlite_db))
    assert toolkit.had_error_recovery is False

    err_out = toolkit.execute_sql_tool("SELECT nonexistent_col FROM orders;")
    assert err_out.startswith("Database Error:")
    assert toolkit.had_error_recovery is False

    ok_out = toolkit.execute_sql_tool("SELECT SUM(amount) FROM orders;")
    assert ok_out.startswith("Success:")
    assert toolkit.had_error_recovery is True


def test_create_safe_code_agent_raises_helpful_error_when_smolagents_missing(
    sample_sqlite_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing optional smolagents raises an actionable ImportError."""
    import importlib

    real_import = importlib.import_module

    def _fake_import(name: str, package: str | None = None) -> Any:
        if name == "smolagents":
            raise ImportError("No module named 'smolagents'")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import)

    with pytest.raises(ImportError, match=r"pip install -e '\.\[smolagents\]'"):
        create_safe_code_agent(db_path=str(sample_sqlite_db), model=object())


def test_create_safe_code_agent_wires_tools_when_smolagents_present(
    sample_sqlite_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When smolagents is installed, CodeAgent receives only the 3 sandboxed tools."""
    captured: dict[str, Any] = {}

    class _FakeCodeAgent:
        def __init__(
            self,
            tools: list[Any],
            model: Any,
            max_steps: int,
            additional_authorized_imports: list[str],
        ) -> None:
            captured["tools"] = tools
            captured["model"] = model
            captured["max_steps"] = max_steps
            captured["additional_authorized_imports"] = additional_authorized_imports

    fake_mod = types.ModuleType("smolagents")
    fake_mod.CodeAgent = _FakeCodeAgent  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "smolagents", fake_mod)

    dummy_model = object()
    agent, toolkit = create_safe_code_agent(
        db_path=str(sample_sqlite_db),
        model=dummy_model,
        max_steps=5,
        timeout_seconds=2.5,
        max_result_rows=100,
    )

    assert isinstance(agent, _FakeCodeAgent)
    assert isinstance(toolkit, SafeSmolagentsToolkit)
    assert captured["model"] is dummy_model
    assert captured["max_steps"] == 5
    assert captured["additional_authorized_imports"] == []
    assert [t.name for t in captured["tools"]] == ["inspect_schema", "sample_data", "execute_sql"]
    assert isinstance(captured["tools"][0], SafeInspectSchemaTool)
    assert isinstance(captured["tools"][1], SafeSampleDataTool)
    assert isinstance(captured["tools"][2], SafeExecuteSQLTool)
    assert toolkit.registry.env.timeout_seconds == 2.5
    assert toolkit.registry.env.max_result_rows == 100


@pytest.mark.parametrize(
    ("raw_output", "fallback_sql", "expected"),
    [
        ("SELECT COUNT(*) FROM orders;", None, "SELECT COUNT(*) FROM orders;"),
        (
            "Here is the SQL:\n```sql\nSELECT full_name FROM customers;\n```",
            None,
            "SELECT full_name FROM customers;",
        ),
        (
            "<final_answer>SELECT SUM(amount) FROM orders;</final_answer>",
            None,
            "SELECT SUM(amount) FROM orders;",
        ),
        (
            "The total revenue across all orders is 495.00.",
            "SELECT SUM(amount) FROM orders;",
            "SELECT SUM(amount) FROM orders;",
        ),
        (
            None,
            "SELECT * FROM customers;",
            "SELECT * FROM customers;",
        ),
    ],
)
def test_extract_sql_from_agent_output(
    raw_output: Any, fallback_sql: str | None, expected: str
) -> None:
    """SQL extraction handles fences, XML tags, raw SQL, and prose fallbacks."""
    assert extract_sql_from_agent_output(raw_output, fallback_sql=fallback_sql) == expected


def test_baseline_runner_and_cli_script_end_to_end(sample_sqlite_db: Path, tmp_path: Path) -> None:
    """End-to-end grading of exact match, error recovery, and summary JSON persistence."""

    class _ScriptedAgent:
        def __init__(self, toolkit: SafeSmolagentsToolkit) -> None:
            self.toolkit = toolkit

        def run(self, task_prompt: str) -> str:
            self.toolkit.inspect_schema_tool("*")
            if "total revenue" in task_prompt.lower():
                # Simulate initial column error followed by self-correction
                self.toolkit.execute_sql_tool("SELECT SUM(price) FROM orders;")
                sql = "SELECT SUM(amount) FROM orders;"
                self.toolkit.execute_sql_tool(sql)
                return f"```sql\n{sql}\n```"
            if "gold" in task_prompt.lower():
                sql = "SELECT COUNT(*) FROM customers WHERE tier = 'gold';"
                self.toolkit.execute_sql_tool(sql)
                return sql
            # Deliberately return wrong query on third question
            sql = "SELECT COUNT(*) FROM customers;"
            self.toolkit.execute_sql_tool(sql)
            return sql

    samples = [
        {
            "instance_id": "q1",
            "db_id": "shop",
            "db_path": str(sample_sqlite_db),
            "question": "What is the total revenue across all orders?",
            "gold_sql": "SELECT SUM(amount) FROM orders;",
        },
        {
            "instance_id": "q2",
            "db_id": "shop",
            "db_path": str(sample_sqlite_db),
            "question": "How many gold tier customers exist?",
            "gold_sql": "SELECT COUNT(*) FROM customers WHERE tier = 'gold';",
        },
        {
            "instance_id": "q3",
            "db_id": "shop",
            "db_path": str(sample_sqlite_db),
            "question": "How many orders have amount above 100?",
            "gold_sql": "SELECT COUNT(*) FROM orders WHERE amount > 100;",
        },
    ]

    out_dir = tmp_path / "out"
    summary_file = tmp_path / "eval_smolagents.json"

    leaderboard = run_smolagents_baseline_evaluation(
        benchmark="spider",
        custom_samples=samples,
        agent_factory=_ScriptedAgent,
        output_dir=out_dir,
        summary_file=summary_file,
    )

    assert summary_file.exists()
    saved = json.loads(summary_file.read_text(encoding="utf-8"))
    assert saved == leaderboard
    spider_metrics = saved["spider"]
    assert spider_metrics["total_samples"] == 3
    assert spider_metrics["valid_execution_rate_va"] == 100.0
    assert spider_metrics["execution_accuracy_ex"] == 66.67
    assert spider_metrics["test_suite_accuracy_ts"] == 66.67
    assert spider_metrics["security_violations_blocked"] == 0
    assert spider_metrics["avg_tool_calls"] >= 2.0

    pred_lines = (out_dir / "spider_predictions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(pred_lines) == 3
    first_pred = json.loads(pred_lines[0])
    assert first_pred["had_recovery"] is True
    assert first_pred["passed_ex"] is True
    assert first_pred["passed_ts"] is True


def test_dry_run_mode_and_arg_parser(sample_sqlite_db: Path, tmp_path: Path) -> None:
    """CLI dry-run mode exercises the full offline deterministic pipeline."""
    parser = build_arg_parser()
    parsed = parser.parse_args(["--benchmark", "spider", "--dry-run", "--max-samples", "2"])
    assert parsed.dry_run is True
    assert parsed.max_samples == 2

    dataset_jsonl = tmp_path / "mini_spider.jsonl"
    dataset_jsonl.write_text(
        json.dumps(
            {
                "instance_id": "dry_1",
                "db_id": "shop",
                "db_path": str(sample_sqlite_db),
                "question": "How many customers are there?",
                "gold_sql": "SELECT COUNT(*) FROM customers;",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    summary_file = tmp_path / "dry_summary.json"
    result = run_smolagents_baseline_evaluation(
        benchmark="spider",
        dataset_path=str(dataset_jsonl),
        model_backend="dry_run",
        output_dir=tmp_path / "dry_out",
        summary_file=summary_file,
    )
    assert result["spider"]["total_samples"] == 1
    assert result["spider"]["valid_execution_rate_va"] == 100.0
    assert result["spider"]["execution_accuracy_ex"] == 100.0


def test_runner_requires_model_or_factory() -> None:
    """SmolagentsBaselineRunner raises ValueError if neither model nor agent_factory is given."""
    with pytest.raises(ValueError, match="Provide either 'model' or a custom 'agent_factory'"):
        SmolagentsBaselineRunner()


def test_spider2_sqlite_auto_uses_flexible_csv_mode(sample_sqlite_db: Path, tmp_path: Path) -> None:
    """spider2_sqlite auto-enables flexible CSV matching and logs external_knowledge count."""
    import pandas as pd

    gold_csv = tmp_path / "local001.csv"
    pd.DataFrame({"tier": ["gold", "silver"], "cnt": [2, 1]}).to_csv(gold_csv, index=False)

    class _ReorderedExtraColAgent:
        def __init__(self, toolkit: SafeSmolagentsToolkit) -> None:
            self.toolkit = toolkit

        def run(self, _prompt: str) -> str:
            # Returns extra column + swapped column order vs gold CSV
            sql = "SELECT COUNT(*) AS cnt, 'extra' AS note, tier FROM customers GROUP BY tier;"
            self.toolkit.execute_sql_tool(sql)
            return sql

    samples = [
        {
            "instance_id": "local001",
            "db_id": "shop",
            "db_path": str(sample_sqlite_db),
            "question": "Count customers by tier.",
            "gold_sql": "SELECT 1;",
            "gold_csv_paths": [str(gold_csv)],
            "external_knowledge_loaded": True,
            "ignore_order": True,
        }
    ]

    summary_file = tmp_path / "eval_smol_sp2.json"
    result = run_smolagents_baseline_evaluation(
        benchmark="spider2_sqlite",
        custom_samples=samples,
        agent_factory=_ReorderedExtraColAgent,
        max_steps=8,
        output_dir=tmp_path / "sp2_out",
        summary_file=summary_file,
    )
    sp2 = result["spider2_sqlite"]
    assert sp2["csv_match_mode"] == "flexible"
    assert sp2["max_steps"] == 8
    assert sp2["external_knowledge_loaded_count"] == 1
    assert sp2["execution_accuracy_ex"] == 100.0
    assert sp2["test_suite_accuracy_ts"] == 100.0

    # Strict mode rejects the exact same reordered + extra-column query
    strict_res = run_smolagents_baseline_evaluation(
        benchmark="spider2_sqlite",
        custom_samples=samples,
        agent_factory=_ReorderedExtraColAgent,
        csv_match_mode="strict",
        output_dir=tmp_path / "sp2_strict_out",
        summary_file=tmp_path / "eval_smol_sp2_strict.json",
    )
    assert strict_res["spider2_sqlite"]["csv_match_mode"] == "strict"
    assert strict_res["spider2_sqlite"]["execution_accuracy_ex"] == 0.0
