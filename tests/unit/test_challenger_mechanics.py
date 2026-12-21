"""Unit tests for Phase 1 SQL-Zero Challenger mechanics (Masker, Gold-Subgraph DDL, Difficulty Gate)."""

from __future__ import annotations

import pytest

from ask_the_database.synthesis import DifficultyGate, SQLTemplateMasker


class TestSQLTemplateMasker:
    """Validate sqlglot AST template masking, gold table extraction, and repetition penalty."""

    def test_structurally_equivalent_queries_share_masked_template(self) -> None:
        masker = SQLTemplateMasker()
        q1 = "SELECT COUNT(*) FROM orders WHERE status = 'shipped' AND total > 100"
        q2 = "SELECT COUNT(*) FROM users WHERE country = 'DE' AND age > 25"
        q3 = "SELECT department, AVG(salary) FROM employees GROUP BY department"

        t1 = masker.mask_sql_template(q1)
        t2 = masker.mask_sql_template(q2)
        t3 = masker.mask_sql_template(q3)

        assert t1 == t2
        assert t1 != t3
        assert "<TAB>" in t1
        assert "<COL>" in t1
        assert "<LIT>" in t1

    def test_extract_gold_tables_excludes_cte_aliases(self) -> None:
        masker = SQLTemplateMasker()
        cte_sql = """
        WITH monthly_sales AS (
            SELECT o.customer_id, SUM(oi.amount) AS rev
            FROM orders o
            JOIN order_items oi ON o.id = oi.order_id
            GROUP BY o.customer_id
        )
        SELECT c.name, ms.rev
        FROM customers c
        JOIN monthly_sales ms ON c.id = ms.customer_id
        """
        analysis = masker.analyze(cte_sql)
        assert analysis.is_read_only_select is True
        assert analysis.has_cte is True
        assert analysis.has_join is True
        assert analysis.has_group_by is True
        assert analysis.is_complex_enterprise is True
        assert analysis.gold_tables == ["customers", "order_items", "orders"]
        assert "monthly_sales" not in analysis.gold_tables

    def test_window_function_detection_and_read_only_safety(self) -> None:
        masker = SQLTemplateMasker()
        win_sql = (
            "SELECT dept, emp_id, RANK() OVER (PARTITION BY dept ORDER BY salary DESC) AS rnk "
            "FROM staff"
        )
        analysis = masker.analyze(win_sql)
        assert analysis.is_read_only_select is True
        assert analysis.has_window is True
        assert analysis.is_complex_enterprise is True
        assert analysis.gold_tables == ["staff"]

        assert masker.is_read_only_select("DROP TABLE staff;") is False
        assert masker.is_read_only_select("DELETE FROM staff WHERE id = 1;") is False
        assert masker.is_read_only_select("SELECT 1; DROP TABLE staff;") is False
        assert masker.is_read_only_select("ATTACH DATABASE ':memory:' AS aux;") is False

    def test_batch_repetition_penalty_formula(self) -> None:
        masker = SQLTemplateMasker()
        batch = [
            "SELECT COUNT(*) FROM t1 WHERE a = 1",
            "SELECT COUNT(*) FROM t2 WHERE b = 2",
            "SELECT COUNT(*) FROM t3 WHERE c = 3",
            "SELECT x, AVG(y) FROM t4 GROUP BY x",
        ]
        penalties = masker.compute_batch_repetition_penalties(batch, penalty_lambda=0.5)
        assert len(penalties) == 4
        # First 3 share template: 0.5 * (3/4) = 0.375; 4th is singleton: 0.5 * (1/4) = 0.125
        assert penalties[0] == pytest.approx(0.375)
        assert penalties[1] == pytest.approx(0.375)
        assert penalties[2] == pytest.approx(0.375)
        assert penalties[3] == pytest.approx(0.125)

    def test_deduplicate_by_db_template(self) -> None:
        masker = SQLTemplateMasker()
        candidates = [
            {
                "db_id": "shop_db",
                "question": "Count shipped orders",
                "gold_sql": "SELECT COUNT(*) FROM orders WHERE status = 'shipped'",
            },
            {
                "db_id": "shop_db",
                "question": "Count cancelled orders",
                "gold_sql": "SELECT COUNT(*) FROM orders WHERE status = 'cancelled'",
            },
            {
                "db_id": "hr_db",
                "question": "Count active staff",
                "gold_sql": "SELECT COUNT(*) FROM staff WHERE status = 'active'",
            },
            {
                "db_id": "shop_db",
                "question": "Total revenue by customer",
                "gold_sql": "SELECT c.name, SUM(o.total) FROM customers c JOIN orders o ON c.id = o.cust_id GROUP BY c.name",
            },
            {
                "db_id": "shop_db",
                "question": "Unsafe mutation",
                "gold_sql": "DELETE FROM orders WHERE id = 1",
            },
        ]
        admitted, telemetry = masker.deduplicate_by_db_template(candidates, max_per_template=1)
        # Duplicate in shop_db dropped, unsafe DELETE dropped, same template in different db_id kept
        assert len(admitted) == 3
        assert telemetry["total_candidates"] == 5
        assert telemetry["admitted_count"] == 3
        assert telemetry["unique_templates"] == 2
        assert telemetry["complex_query_count"] == 1
        assert admitted[-1]["gold_tables"] == ["customers", "orders"]


class TestDifficultyGate:
    """Validate SQL-Zero difficulty gate d(k), SQL leakage filter, and Challenger reward."""

    def test_canonical_n5_difficulty_curve_peaks_at_k1(self) -> None:
        gate = DifficultyGate(num_rollouts=5)
        expected = [
            (0, 0.0, False, "ambiguous_or_unsolvable"),
            (1, 1.0, True, "hard_yet_solvable"),
            (2, 0.6, True, "moderate"),
            (3, 0.3, True, "moderate"),
            (4, 0.1, True, "easy"),
            (5, 0.0, False, "trivial"),
        ]
        for k, exp_r, exp_admit, exp_bucket in expected:
            res = gate.evaluate(num_matches=k)
            assert res.difficulty_reward == pytest.approx(exp_r)
            assert res.admitted is exp_admit
            assert res.bucket == exp_bucket

    def test_sql_leakage_and_format_integrity_gate(self) -> None:
        gate = DifficultyGate(num_rollouts=5)
        sql = "SELECT customer_id, SUM(amount) FROM orders GROUP BY customer_id"

        # Clean natural-language question passes
        clean = gate.score_challenger_candidate(
            question="What is the total order amount for each customer?",
            gold_sql=sql,
            num_matches=1,
            repetition_penalty=0.1,
            executes_valid=True,
            non_empty_result=True,
        )
        assert clean.admitted is True
        assert clean.difficulty_reward == pytest.approx(1.0)
        assert clean.format_reward == pytest.approx(2.0 / 3.0)
        assert clean.total_reward == pytest.approx((2.0 / 3.0) + 1.0 - 0.1)

        # Leaked SQL rejected with reward 0
        leaked = gate.score_challenger_candidate(
            question="Run SELECT customer_id FROM orders GROUP BY customer_id",
            gold_sql=sql,
            num_matches=1,
        )
        assert leaked.admitted is False
        assert leaked.total_reward == 0.0
        assert leaked.rejection_reason == "sql_leakage_in_question"

        # Empty result set rejected
        empty = gate.score_challenger_candidate(
            question="List all customers with negative IDs",
            gold_sql=sql,
            num_matches=1,
            non_empty_result=False,
        )
        assert empty.admitted is False
        assert empty.rejection_reason == "empty_result_set"

        # Trivial k=5 rejected
        trivial = gate.score_challenger_candidate(
            question="How many orders exist?",
            gold_sql=sql,
            num_matches=5,
        )
        assert trivial.admitted is False
        assert trivial.rejection_reason == "difficulty_bucket:trivial"
