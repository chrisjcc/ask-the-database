"""Unit tests for Spider 2.0-SQLite benchmark preparation and evaluation."""

import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from ask_the_database.data.spider2 import prepare_spider2_sqlite_tasks, resolve_db_path
from ask_the_database.environment.base import ExecutionResult
from ask_the_database.rewards.execution_reward import ExecutionEquivalenceEvaluator


@pytest.fixture
def mock_spider2_raw(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """Create synthetic raw Spider 2.0-Lite files for testing."""
    raw_file = tmp_path / "spider2-lite.jsonl"
    db_dir = tmp_path / "databases"
    gold_dir = tmp_path / "gold"
    out_file = tmp_path / "processed" / "spider2_sqlite.jsonl"

    db_dir.mkdir(parents=True)
    gold_dir.mkdir(parents=True)

    # 1. Create mock sqlite DB
    db_path = db_dir / "E_commerce.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE orders (order_id INT, customer_id INT, amount REAL);")
    conn.execute("INSERT INTO orders VALUES (1, 101, 150.5), (2, 102, 200.0), (3, 101, 50.0);")
    conn.close()

    # 2. Create mock gold CSV
    gold_df = pd.DataFrame({"customer_id": [101, 102], "total_amount": [200.5, 200.0]})
    gold_df.to_csv(gold_dir / "local001.csv", index=False)

    # 3. Create mock spider2-lite.jsonl with a mix of BQ, SF, and local SQLite tasks
    raw_lines = [
        {"instance_id": "bq001", "db": "ga4", "question": "BQ question 1"},
        {
            "instance_id": "local001",
            "db": "E_commerce",
            "question": "What is the total spend per customer?",
            "external_knowledge": "rfm.md",
        },
        {"instance_id": "sf001", "db": "PATENTS", "question": "Snowflake question 1"},
        {
            "instance_id": "local002",
            "db": "E_commerce",
            "question": "What is the average order amount?",
            "external_knowledge": None,
        },
    ]

    with open(raw_file, "w", encoding="utf-8") as f:
        for line in raw_lines:
            f.write(json.dumps(line) + "\n")

    return raw_file, db_dir, gold_dir, out_file


def test_prepare_spider2_sqlite_tasks(mock_spider2_raw: tuple[Path, Path, Path, Path]) -> None:
    """Verify that only local SQLite tasks are filtered and correctly structured."""
    raw_file, db_dir, gold_dir, out_file = mock_spider2_raw

    tasks = prepare_spider2_sqlite_tasks(
        source_file=raw_file,
        db_dir=db_dir,
        gold_dir=gold_dir,
        output_file=out_file,
        allow_download=False,
    )

    # Out of 4 raw tasks, exactly 2 are local SQLite tasks
    assert len(tasks) == 2
    assert tasks[0]["instance_id"] == "local001"
    assert "rfm.md" in tasks[0]["question"]
    assert tasks[0]["db_id"] == "E_commerce"
    assert Path(tasks[0]["db_path"]).exists()
    assert tasks[0]["gold_csv_path"] is not None
    assert Path(tasks[0]["gold_csv_path"]).exists()

    assert tasks[1]["instance_id"] == "local002"
    assert tasks[1]["gold_csv_path"] is None  # gold CSV for local002 was not created

    # Verify JSONL output file exists and has 2 lines
    assert out_file.exists()
    with open(out_file, encoding="utf-8") as f:
        lines = [json.loads(line) for line in f]
    assert len(lines) == 2


def test_resolve_db_path(tmp_path: Path) -> None:
    """Verify database path resolution across flat and nested structures."""
    db_dir = tmp_path / "dbs"
    db_dir.mkdir()

    # Flat database
    flat_db = db_dir / "Analytics.sqlite"
    flat_db.touch()
    assert resolve_db_path("Analytics", db_dir) == flat_db

    # Nested database
    nested_dir = db_dir / "Enterprise"
    nested_dir.mkdir()
    nested_db = nested_dir / "Enterprise.sqlite"
    nested_db.touch()
    assert resolve_db_path("Enterprise", db_dir) == nested_db


def test_gold_csv_execution_equivalence(tmp_path: Path) -> None:
    """Verify that generated execution results match gold CSV reference tables."""
    evaluator = ExecutionEquivalenceEvaluator()

    # Create mock gold CSV
    gold_csv = tmp_path / "ref.csv"
    gold_df = pd.DataFrame({"id": [1, 2], "val": [10.5, 20.0]})
    gold_df.to_csv(gold_csv, index=False)

    # 1. Matching candidate result
    match_result = ExecutionResult(
        success=True,
        data=[(1, 10.5), (2, 20.0)],
        columns=["id", "val"],
        row_count=2,
        execution_time_ms=1.2,
        error_message=None,
        error_type=None,
    )

    loaded_df = pd.read_csv(gold_csv)
    gold_tuples = [tuple(r) for r in loaded_df.to_numpy()]
    gold_res = ExecutionResult(
        success=True,
        data=gold_tuples,
        columns=list(loaded_df.columns),
        row_count=len(gold_tuples),
        execution_time_ms=0.0,
        error_message=None,
        error_type=None,
    )

    cmp_match = evaluator.compare(match_result, gold_res)
    assert cmp_match.is_equivalent is True

    # 2. Non-matching candidate result
    mismatch_result = ExecutionResult(
        success=True,
        data=[(1, 99.9), (2, 20.0)],
        columns=["id", "val"],
        row_count=2,
        execution_time_ms=1.1,
        error_message=None,
        error_type=None,
    )
    cmp_mismatch = evaluator.compare(mismatch_result, gold_res)
    assert cmp_mismatch.is_equivalent is False


def test_resolve_gold_paths_and_local_map(tmp_path: Path) -> None:
    """Verify resolution of multi-candidate gold CSVs and local-map.jsonl."""
    from ask_the_database.data.spider2.preprocessor import (
        Spider2SQLitePreprocessor,
        resolve_gold_paths,
    )

    gold_dir = tmp_path / "gold"
    gold_dir.mkdir()
    (gold_dir / "local002_a.csv").touch()
    (gold_dir / "local002_b.csv").touch()
    (gold_dir / "local010.csv").touch()

    # Multi-candidate resolution
    paths_002 = resolve_gold_paths("local002", gold_dir)
    assert len(paths_002) == 2
    assert any("local002_a.csv" in str(p) for p in paths_002)
    assert any("local002_b.csv" in str(p) for p in paths_002)

    # Single-candidate resolution
    paths_010 = resolve_gold_paths("local010", gold_dir)
    assert len(paths_010) == 1
    assert "local010.csv" in str(paths_010[0])

    # local-map.jsonl support
    db_dir = tmp_path / "dbs"
    db_dir.mkdir()
    (db_dir / "local-map.jsonl").write_text(
        json.dumps({"local002": "E_commerce"}), encoding="utf-8"
    )
    (db_dir / "E_commerce.sqlite").touch()

    tasks_file = tmp_path / "tasks.jsonl"
    tasks_file.write_text(
        json.dumps({"instance_id": "local002", "db": "", "question": "What is total revenue?"})
        + "\n",
        encoding="utf-8",
    )

    preprocessor = Spider2SQLitePreprocessor(db_dir=db_dir, gold_dir=gold_dir)
    tasks = preprocessor.extract_tasks(tasks_file, allow_download=False)
    assert len(tasks) == 1
    assert tasks[0]["db_id"] == "E_commerce"
    assert "E_commerce.sqlite" in tasks[0]["db_path"]
    assert len(tasks[0]["gold_csv_paths"]) == 2


def test_external_knowledge_injection_truncation_and_metadata(tmp_path: Path) -> None:
    """Verify markdown doc injection, truncation, path traversal guard, and metadata loading."""
    from ask_the_database.data.spider2.preprocessor import (
        Spider2SQLitePreprocessor,
        resolve_external_knowledge_doc,
    )

    raw_dir = tmp_path / "raw"
    docs_dir = raw_dir / "documents"
    db_dir = tmp_path / "dbs"
    gold_dir = tmp_path / "gold"
    for d in (docs_dir, db_dir, gold_dir):
        d.mkdir(parents=True)

    (docs_dir / "RFM_definition.md").write_text(
        "# RFM Definition\nRecency = days since last delivered order.", encoding="utf-8"
    )
    (docs_dir / "huge.md").write_text("A" * 500, encoding="utf-8")
    (db_dir / "E_commerce.sqlite").touch()

    eval_meta = raw_dir / "spider2-lite_eval.jsonl"
    eval_meta.write_text(
        json.dumps({"instance_id": "local003", "condition_cols": [1], "ignore_order": False})
        + "\n",
        encoding="utf-8",
    )

    src_jsonl = raw_dir / "spider2-lite.jsonl"
    src_jsonl.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "instance_id": "local003",
                        "db": "E_commerce",
                        "question": "Compute average spend per RFM segment.",
                        "external_knowledge": "RFM_definition.md",
                    }
                ),
                json.dumps(
                    {
                        "instance_id": "local004",
                        "db": "E_commerce",
                        "question": "Long doc query.",
                        "external_knowledge": "huge.md",
                    }
                ),
                json.dumps(
                    {
                        "instance_id": "local005",
                        "db": "E_commerce",
                        "question": "Missing doc query.",
                        "external_knowledge": "does_not_exist.md",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    preprocessor = Spider2SQLitePreprocessor(
        db_dir=db_dir,
        gold_dir=gold_dir,
        max_doc_chars=120,
    )
    tasks = preprocessor.extract_tasks(src_jsonl, allow_download=False)
    assert len(tasks) == 3

    # Doc injected + metadata attached via auto-discovered sibling files
    t3 = tasks[0]
    assert t3["external_knowledge_loaded"] is True
    assert "External Knowledge (RFM_definition.md):" in t3["question"]
    assert "Recency = days since last delivered order." in t3["question"]
    assert t3["condition_cols"] == [1]
    assert t3["ignore_order"] is False

    # Oversized doc truncated cleanly
    t4 = tasks[1]
    assert t4["external_knowledge_loaded"] is True
    assert "truncated" in t4["question"]

    # Missing doc falls back gracefully to legacy context note
    t5 = tasks[2]
    assert t5["external_knowledge_loaded"] is False
    assert "(Context note: Refer to does_not_exist.md)" in t5["question"]

    # Basename guard prevents escaping documents_dir
    secret = tmp_path / "secret.md"
    secret.write_text("TOP SECRET", encoding="utf-8")
    assert resolve_external_knowledge_doc("../secret.md", docs_dir) is None


def test_flexible_csv_column_equivalence() -> None:
    """Verify Spider 2.0 flexible column-vector matching while preserving strict compare()."""
    evaluator = ExecutionEquivalenceEvaluator()

    gold = ExecutionResult(
        success=True,
        data=[(101, 200.50), (102, 199.99)],
        columns=["customer_id", "total_amount"],
        row_count=2,
        execution_time_ms=0.0,
        error_message=None,
        error_type=None,
    )

    # 1. Reordered columns + extra auxiliary column + small float rounding delta
    gen_flex = ExecutionResult(
        success=True,
        data=[(199.995, "Bob", 102), (200.504, "Alice", 101)],
        columns=["total", "name", "cid"],
        row_count=2,
        execution_time_ms=0.5,
        error_message=None,
        error_type=None,
    )
    assert evaluator.compare(gen_flex, gold).is_equivalent is False  # Strict mode rejects
    assert (
        evaluator.compare_flexible_columns(
            gen_flex, gold, ignore_order=True, float_tolerance=1e-2
        ).is_equivalent
        is True
    )

    # 2. Tighter tolerance rejects 0.005 delta
    assert (
        evaluator.compare_flexible_columns(
            gen_flex, gold, ignore_order=True, float_tolerance=1e-4
        ).is_equivalent
        is False
    )

    # 3. Respects ignore_order=False
    assert (
        evaluator.compare_flexible_columns(
            gen_flex, gold, ignore_order=False, float_tolerance=1e-2
        ).is_equivalent
        is False
    )

    # 4. Supports condition_cols subset matching
    gen_subset = ExecutionResult(
        success=True,
        data=[(200.50,), (199.99,)],
        columns=["total"],
        row_count=2,
        execution_time_ms=0.5,
        error_message=None,
        error_type=None,
    )
    assert (
        evaluator.compare_flexible_columns(gen_subset, gold, condition_cols=[1]).is_equivalent
        is True
    )

    # 5. Distinct matching: two identical gold columns require two matching gen columns
    gold_dup = ExecutionResult(
        success=True,
        data=[(1, 1), (2, 2)],
        columns=["a", "b"],
        row_count=2,
        execution_time_ms=0.0,
        error_message=None,
        error_type=None,
    )
    gen_only_one = ExecutionResult(
        success=True,
        data=[(1, 9), (2, 8)],
        columns=["a", "other"],
        row_count=2,
        execution_time_ms=0.0,
        error_message=None,
        error_type=None,
    )
    assert evaluator.compare_flexible_columns(gen_only_one, gold_dup).is_equivalent is False

    # 6. NaN / None handling
    gold_nan = ExecutionResult(
        success=True,
        data=[(1, float("nan")), (2, "active")],
        columns=["id", "status"],
        row_count=2,
        execution_time_ms=0.0,
        error_message=None,
        error_type=None,
    )
    gen_none = ExecutionResult(
        success=True,
        data=[("ACTIVE", 2), (None, 1)],
        columns=["status", "id"],
        row_count=2,
        execution_time_ms=0.0,
        error_message=None,
        error_type=None,
    )
    assert evaluator.compare_flexible_columns(gen_none, gold_nan, ignore_order=True).is_equivalent


def test_spider2_eval_config_defaults() -> None:
    """Verify Spider 2.0-SQLite Hydra config enables extended turn budget and flexible CSV mode."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.load("configs/evaluation/spider2_sqlite.yaml")
    assert int(cfg.max_turns) >= 8
    assert str(cfg.csv_match_mode) == "flexible"
    assert float(cfg.csv_float_tolerance) == pytest.approx(0.01)


def test_download_github_metadata_uses_sparse_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify download_github_metadata uses blobless sparse checkout outside /tmp."""
    from scripts.download_spider2_lite import download_github_metadata

    calls: list[list[str]] = []

    def _fake_run(cmd: list[str], check: bool = True) -> None:
        calls.append(cmd)
        if "clone" in cmd:
            clone_dir = Path(cmd[-1])
            lite_dir = clone_dir / "spider2-lite"
            docs_dir = lite_dir / "resource" / "documents"
            gold_dir = lite_dir / "evaluation_suite" / "gold" / "exec_result"
            docs_dir.mkdir(parents=True, exist_ok=True)
            gold_dir.mkdir(parents=True, exist_ok=True)
            (lite_dir / "spider2-lite.jsonl").write_text('{"instance_id":"local001"}\n')
            (gold_dir / "local001.csv").write_text("a\n1\n")
            (docs_dir / "rfm.md").write_text("# RFM\n")

    monkeypatch.setattr("scripts.download_spider2_lite.subprocess.run", _fake_run)

    raw_dir = tmp_path / "raw" / "spider2_lite"
    download_github_metadata(raw_dir)

    clone_cmd = calls[0]
    assert "--filter=blob:none" in clone_cmd
    assert "--no-checkout" in clone_cmd
    # Temp clone directory should be placed under raw_dir.parent, never /tmp
    assert Path(clone_cmd[-1]).parent == raw_dir.parent
    assert any("sparse-checkout" in cmd and "set" in cmd for cmd in calls)
    assert (raw_dir / "spider2-lite.jsonl").exists()
    assert (raw_dir / "gold" / "local001.csv").exists()
    assert (raw_dir / "documents" / "rfm.md").exists()
