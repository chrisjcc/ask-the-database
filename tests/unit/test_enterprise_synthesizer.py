"""Unit and integration tests for Phase 2 Offline Enterprise Task Synthesizer."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from ask_the_database.synthesis import (
    BoundedSliceMutationVerifier,
    EnterpriseTaskSynthesizer,
    SubgraphSchemaSampler,
)


def _create_sample_enterprise_db(db_path: Path) -> None:
    """Create a realistic multi-table enterprise SQLite database with FKs and analytical rows."""
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            region TEXT,
            segment TEXT
        );
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER,
            order_total REAL,
            status TEXT,
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
        );
        CREATE TABLE order_items (
            item_id INTEGER PRIMARY KEY,
            order_id INTEGER,
            sku TEXT,
            quantity INTEGER,
            unit_price REAL,
            FOREIGN KEY (order_id) REFERENCES orders(order_id)
        );
        """
    )
    customers = [
        (1, "EMEA", "Enterprise"),
        (2, "NA", "SMB"),
        (3, "APAC", "Enterprise"),
        (4, "EMEA", "MidMarket"),
    ]
    orders = [
        (10, 1, 500.0, "completed"),
        (11, 1, 750.0, "completed"),
        (12, 2, 120.0, "completed"),
        (13, 3, 980.0, "shipped"),
        (14, 4, 310.0, "completed"),
    ]
    items = [
        (100, 10, "SKU-A", 2, 250.0),
        (101, 11, "SKU-B", 3, 250.0),
        (102, 12, "SKU-A", 1, 120.0),
        (103, 13, "SKU-C", 4, 245.0),
        (104, 14, "SKU-B", 2, 155.0),
    ]
    conn.executemany("INSERT INTO customers VALUES (?, ?, ?)", customers)
    conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", orders)
    conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?)", items)
    conn.commit()
    conn.close()


def test_bounded_slice_mutation_verifier_accepts_valid_and_rejects_bad_sql(tmp_path: Path) -> None:
    """Verify BoundedSliceMutationVerifier passes valid analytical SQL and rejects empty/unsafe SQL."""
    db_path = tmp_path / "erp.sqlite"
    _create_sample_enterprise_db(db_path)

    verifier = BoundedSliceMutationVerifier(max_rows_per_table=100, num_mutations=3, seed=42)
    valid_sql = (
        "SELECT c.region, SUM(o.order_total) AS total_rev "
        "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
        "GROUP BY c.region"
    )
    rep = verifier.verify_gold_query(db_path, valid_sql, gold_tables=["customers", "orders"])
    assert rep.verified is True
    assert rep.base_row_count == 3
    assert rep.mutations_passed == 3

    # Empty result rejected
    empty_rep = verifier.verify_gold_query(
        db_path,
        "SELECT * FROM customers WHERE region = 'NONEXISTENT'",
        gold_tables=["customers"],
    )
    assert empty_rep.verified is False
    assert empty_rep.reason == "empty_result_set"

    # Unsafe DDL/DML rejected
    unsafe_rep = verifier.verify_gold_query(db_path, "DROP TABLE customers;")
    assert unsafe_rep.verified is False
    assert unsafe_rep.reason == "not_read_only_select"

    # Non-deterministic rejected
    nondet_rep = verifier.verify_gold_query(db_path, "SELECT RANDOM() FROM customers")
    assert nondet_rep.verified is False
    assert nondet_rep.reason == "non_deterministic_sql"

    # Candidate vs gold equivalence check on bounded mutations
    assert verifier.check_candidate_matches_gold(
        db_path,
        candidate_sql=(
            "SELECT customers.region, SUM(orders.order_total) "
            "FROM orders INNER JOIN customers ON orders.customer_id = customers.customer_id "
            "GROUP BY customers.region"
        ),
        gold_sql=valid_sql,
        gold_tables=["customers", "orders"],
    )
    assert not verifier.check_candidate_matches_gold(
        db_path,
        candidate_sql="SELECT region, COUNT(*) FROM customers GROUP BY region",
        gold_sql=valid_sql,
        gold_tables=["customers", "orders"],
    )


def test_subgraph_sampler_discovers_fk_edges_and_formats_compact_ddl(tmp_path: Path) -> None:
    """Verify SubgraphSchemaSampler extracts FK edges and compact gold-subgraph DDL."""
    db_path = tmp_path / "erp.sqlite"
    _create_sample_enterprise_db(db_path)

    sampler = SubgraphSchemaSampler()
    tables = sampler.inspect_database(db_path)
    assert set(tables.keys()) == {"customers", "orders", "order_items"}

    edges = sampler.find_join_edges(tables)
    assert any(e[0] == "orders" and e[2] == "customers" for e in edges)
    assert any(e[0] == "order_items" and e[2] == "orders" for e in edges)

    compact_ddl = sampler.format_subgraph_ddl(tables, ["customers", "orders"])
    assert "CREATE TABLE customers" in compact_ddl
    assert "CREATE TABLE orders" in compact_ddl
    assert "CREATE TABLE order_items" not in compact_ddl


def test_enterprise_task_synthesizer_end_to_end_catalog_mode(tmp_path: Path) -> None:
    """Verify EnterpriseTaskSynthesizer synthesizes diverse, mutation-verified tasks with gold_tables."""
    dbs_dir = tmp_path / "spider2_dbt"
    dbs_dir.mkdir(parents=True, exist_ok=True)
    _create_sample_enterprise_db(dbs_dir / "erp_alpha.sqlite")
    _create_sample_enterprise_db(dbs_dir / "erp_beta.sqlite")

    out_jsonl = tmp_path / "enterprise_synthesized.jsonl"
    summary_json = tmp_path / "enterprise_synthesis_summary.json"

    synth = EnterpriseTaskSynthesizer(databases_dir=dbs_dir, seed=42)
    summary = synth.synthesize(
        output_jsonl=out_jsonl,
        summary_json=summary_json,
        mode="catalog",
        max_candidates_per_db=20,
    )

    assert summary["databases_discovered"] == 2
    assert summary["databases_covered"] == 2
    assert summary["admitted_tasks"] >= 6
    assert summary["complex_query_ratio"] >= 0.5
    assert summary["ddl_within_budget_ratio"] == 1.0
    assert out_jsonl.is_file()
    assert summary_json.is_file()

    rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == summary["admitted_tasks"]
    for row in rows:
        assert row["mutation_verified"] is True
        assert isinstance(row["gold_tables"], list) and len(row["gold_tables"]) >= 1
        assert row["gold_ddl_tokens_est"] <= 2500
        assert row["masked_template"]
