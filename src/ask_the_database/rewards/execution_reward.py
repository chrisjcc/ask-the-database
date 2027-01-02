"""Execution equivalence evaluator for SQL query results."""

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any

from ask_the_database.environment.base import ExecutionResult


@dataclass(frozen=True)
class ExecutionEquivalenceResult:
    """Comparison result between generated and gold query execution."""

    is_equivalent: bool
    gold_executed: bool
    gen_executed: bool
    gold_row_count: int
    gen_row_count: int
    strict_order_checked: bool
    error_reason: (
        str | None
    )  # "GOLD_EXEC_ERROR", "GEN_EXEC_ERROR", "ROW_COUNT_MISMATCH", "ORDER_MISMATCH", "CONTENT_MISMATCH", None


class ExecutionEquivalenceEvaluator:
    """Evaluates tabular result set equivalence between two SQL queries."""

    def __init__(self, float_tolerance: float = 1e-4) -> None:
        self.float_tolerance = float_tolerance

    def _normalize_cell(self, cell: Any) -> Any:
        """Normalize individual cell values for comparison."""
        if cell is None:
            return None
        if isinstance(cell, float):
            return round(cell, 4)
        if isinstance(cell, int | bool):
            return cell
        # String normalization: strip whitespace and standardize casing
        str_val = str(cell).strip()
        # Attempt numeric cast if string is a number
        try:
            float_val = float(str_val)
            return round(float_val, 4)
        except ValueError:
            return str_val.lower()

    def _normalize_row(self, row: tuple[Any, ...]) -> tuple[Any, ...]:
        """Normalize a single row of values."""
        return tuple(self._normalize_cell(c) for c in row)

    def compare(
        self,
        gen_result: ExecutionResult,
        gold_result: ExecutionResult,
        requires_strict_order: bool = False,
    ) -> ExecutionEquivalenceResult:
        """Compare two execution results for multiset semantic equivalence."""
        if not gold_result.success or gold_result.data is None:
            return ExecutionEquivalenceResult(
                is_equivalent=False,
                gold_executed=False,
                gen_executed=gen_result.success,
                gold_row_count=0,
                gen_row_count=gen_result.row_count,
                strict_order_checked=requires_strict_order,
                error_reason="GOLD_EXEC_ERROR",
            )

        if not gen_result.success or gen_result.data is None:
            return ExecutionEquivalenceResult(
                is_equivalent=False,
                gold_executed=True,
                gen_executed=False,
                gold_row_count=gold_result.row_count,
                gen_row_count=0,
                strict_order_checked=requires_strict_order,
                error_reason="GEN_EXEC_ERROR",
            )

        # Normalize rows
        norm_gold = [self._normalize_row(r) for r in gold_result.data]
        norm_gen = [self._normalize_row(r) for r in gen_result.data]

        # Check row count
        if len(norm_gold) != len(norm_gen):
            return ExecutionEquivalenceResult(
                is_equivalent=False,
                gold_executed=True,
                gen_executed=True,
                gold_row_count=len(norm_gold),
                gen_row_count=len(norm_gen),
                strict_order_checked=requires_strict_order,
                error_reason="ROW_COUNT_MISMATCH",
            )

        # Strict sequence equality (if ORDER BY is enforced)
        if requires_strict_order:
            is_match = norm_gold == norm_gen
            return ExecutionEquivalenceResult(
                is_equivalent=is_match,
                gold_executed=True,
                gen_executed=True,
                gold_row_count=len(norm_gold),
                gen_row_count=len(norm_gen),
                strict_order_checked=True,
                error_reason=None if is_match else "ORDER_MISMATCH",
            )

        # Order-agnostic multiset (bag) comparison
        gold_counter = Counter(norm_gold)
        gen_counter = Counter(norm_gen)

        is_match = gold_counter == gen_counter
        return ExecutionEquivalenceResult(
            is_equivalent=is_match,
            gold_executed=True,
            gen_executed=True,
            gold_row_count=len(norm_gold),
            gen_row_count=len(norm_gen),
            strict_order_checked=False,
            error_reason=None if is_match else "CONTENT_MISMATCH",
        )

    @staticmethod
    def _normalize_flex_cell(cell: Any) -> Any:
        """Normalize a single cell for Spider 2.0 flexible CSV vector comparison."""
        if cell is None:
            return None
        if isinstance(cell, bool):
            return int(cell)
        if isinstance(cell, int):
            return float(cell)
        if isinstance(cell, float):
            if math.isnan(cell):
                return None
            return cell
        str_val = str(cell).strip()
        if str_val == "" or str_val.lower() in {"nan", "none", "null"}:
            return None
        try:
            parsed = float(str_val)
            return None if math.isnan(parsed) else parsed
        except ValueError:
            return str_val.lower()

    @staticmethod
    def _flex_sort_key(value: Any) -> tuple[int, float, str]:
        """Type-safe sort key for mixed None / numeric / string column vectors."""
        if value is None:
            return (0, 0.0, "")
        if isinstance(value, int | float):
            return (1, float(value), "")
        return (2, 0.0, str(value))

    @staticmethod
    def _flex_cells_equal(a: Any, b: Any, tol: float) -> bool:
        """Compare two normalized flexible cells with numeric tolerance."""
        if a is None or b is None:
            return bool(a is None and b is None)
        if isinstance(a, int | float) and isinstance(b, int | float):
            return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=tol)
        return bool(a == b)

    @classmethod
    def _vectors_match(cls, gold_vec: list[Any], gen_vec: list[Any], tol: float) -> bool:
        """Return True if two equal-length column vectors match element-wise within ``tol``."""
        if len(gold_vec) != len(gen_vec):
            return False
        return all(cls._flex_cells_equal(g, p, tol) for g, p in zip(gold_vec, gen_vec, strict=True))

    def compare_flexible_columns(
        self,
        gen_result: ExecutionResult,
        gold_result: ExecutionResult,
        ignore_order: bool = True,
        condition_cols: list[int] | None = None,
        float_tolerance: float = 1e-2,
    ) -> ExecutionEquivalenceResult:
        """Compare results using Spider 2.0-Lite flexible column-vector matching.

        Matches every required gold column vector (or the subset indexed by
        ``condition_cols``) to a **distinct** generated column vector, independent
        of column order or extra auxiliary columns in ``gen_result``.

        Note: Strict Spider 1.0 evaluation remains in :meth:`compare` unchanged.
        """
        strict_order = not ignore_order
        if not gold_result.success or gold_result.data is None:
            return ExecutionEquivalenceResult(
                is_equivalent=False,
                gold_executed=False,
                gen_executed=gen_result.success,
                gold_row_count=0,
                gen_row_count=gen_result.row_count,
                strict_order_checked=strict_order,
                error_reason="GOLD_EXEC_ERROR",
            )

        if not gen_result.success or gen_result.data is None:
            return ExecutionEquivalenceResult(
                is_equivalent=False,
                gold_executed=True,
                gen_executed=False,
                gold_row_count=gold_result.row_count,
                gen_row_count=0,
                strict_order_checked=strict_order,
                error_reason="GEN_EXEC_ERROR",
            )

        gold_rows = gold_result.data
        gen_rows = gen_result.data
        if len(gold_rows) != len(gen_rows):
            return ExecutionEquivalenceResult(
                is_equivalent=False,
                gold_executed=True,
                gen_executed=True,
                gold_row_count=len(gold_rows),
                gen_row_count=len(gen_rows),
                strict_order_checked=strict_order,
                error_reason="ROW_COUNT_MISMATCH",
            )

        if not gold_rows:
            return ExecutionEquivalenceResult(
                is_equivalent=True,
                gold_executed=True,
                gen_executed=True,
                gold_row_count=0,
                gen_row_count=0,
                strict_order_checked=strict_order,
                error_reason=None,
            )

        num_gold_cols = len(gold_rows[0])
        num_gen_cols = len(gen_rows[0])

        if condition_cols:
            selected_indices = [idx for idx in condition_cols if 0 <= idx < num_gold_cols]
            if not selected_indices:
                selected_indices = list(range(num_gold_cols))
        else:
            selected_indices = list(range(num_gold_cols))

        if num_gen_cols < len(selected_indices):
            return ExecutionEquivalenceResult(
                is_equivalent=False,
                gold_executed=True,
                gen_executed=True,
                gold_row_count=len(gold_rows),
                gen_row_count=len(gen_rows),
                strict_order_checked=strict_order,
                error_reason="CONTENT_MISMATCH",
            )

        gold_cols: list[list[Any]] = []
        for c_idx in selected_indices:
            vec = [self._normalize_flex_cell(row[c_idx]) for row in gold_rows]
            if ignore_order:
                vec.sort(key=self._flex_sort_key)
            gold_cols.append(vec)

        gen_cols: list[list[Any]] = []
        for c_idx in range(num_gen_cols):
            vec = [self._normalize_flex_cell(row[c_idx]) for row in gen_rows]
            if ignore_order:
                vec.sort(key=self._flex_sort_key)
            gen_cols.append(vec)

        # Build bipartite adjacency list and find maximum matching (distinct gen column per gold col)
        adj: list[list[int]] = [
            [
                gen_idx
                for gen_idx, gen_vec in enumerate(gen_cols)
                if self._vectors_match(gold_vec, gen_vec, tol=float_tolerance)
            ]
            for gold_vec in gold_cols
        ]
        match_gen_to_gold: dict[int, int] = {}

        def _try_match(gold_idx: int, seen: set[int]) -> bool:
            for gen_idx in adj[gold_idx]:
                if gen_idx in seen:
                    continue
                seen.add(gen_idx)
                if gen_idx not in match_gen_to_gold or _try_match(match_gen_to_gold[gen_idx], seen):
                    match_gen_to_gold[gen_idx] = gold_idx
                    return True
            return False

        matched = sum(1 for g_idx in range(len(gold_cols)) if _try_match(g_idx, set()))
        is_match = matched == len(gold_cols)

        return ExecutionEquivalenceResult(
            is_equivalent=is_match,
            gold_executed=True,
            gen_executed=True,
            gold_row_count=len(gold_rows),
            gen_row_count=len(gen_rows),
            strict_order_checked=strict_order,
            error_reason=None
            if is_match
            else ("ORDER_MISMATCH" if strict_order else "CONTENT_MISMATCH"),
        )
