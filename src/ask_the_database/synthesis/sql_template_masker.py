"""Masked-SQL-Template Canonicalizer, Repetition Penalty & Gold-Subgraph Extractor.

Adapts SQL-Zero's Masked-SQL-Template Repetition Penalty (rho = lambda * |c| / |B|)
and deduplication mechanism (arXiv:2609.04697) using sqlglot AST canonicalization,
while simultaneously extracting exact real table references (excluding CTE aliases)
for compact Gold-Subgraph DDL injection into PrivilegedSchemaTeacher.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

import sqlglot
from sqlglot import exp

_FORBIDDEN_AST_TYPES = (
    exp.Drop,
    exp.Delete,
    exp.Insert,
    exp.Update,
    exp.Alter,
    exp.Create,
    exp.Command,
)

_FORBIDDEN_KEYWORDS = (
    "DROP",
    "DELETE",
    "INSERT",
    "UPDATE",
    "ALTER",
    "CREATE",
    "ATTACH",
    "DETACH",
    "REINDEX",
    "VACUUM",
    "PRAGMA",
)


@dataclass(frozen=True)
class SQLTemplateAnalysis:
    """Structural and canonical template analysis of a candidate SQL query."""

    masked_template: str
    gold_tables: list[str]
    has_join: bool
    has_cte: bool
    has_window: bool
    has_subquery: bool
    has_group_by: bool
    is_complex_enterprise: bool
    is_read_only_select: bool
    parse_error: str | None = None


class SQLTemplateMasker:
    """Canonicalizes SQL queries into literal/identifier-masked templates via sqlglot AST."""

    def __init__(self, dialect: str = "sqlite") -> None:
        self.dialect = dialect

    def _parse_single(self, sql: str) -> Any | None:
        """Parse SQL into a single AST expression, returning None on parse failure or multi-statement."""
        cleaned = (sql or "").strip()
        if not cleaned:
            return None
        try:
            statements = [s for s in sqlglot.parse(cleaned, read=self.dialect) if s is not None]
        except Exception:
            return None
        if len(statements) != 1:
            return None
        return statements[0]

    def is_read_only_select(self, sql: str) -> bool:
        """Verify query is a single read-only SELECT / UNION / WITH statement without mutations."""
        cleaned = (sql or "").strip()
        if not cleaned:
            return False
        # Fast lexical guard against non-read-only commands (e.g., ATTACH/DETACH/PRAGMA)
        upper_tokens = set(re.findall(r"\b[A-Z_]+\b", cleaned.upper()))
        if any(kw in upper_tokens for kw in _FORBIDDEN_KEYWORDS):
            return False

        ast = self._parse_single(cleaned)
        if ast is None:
            return False
        if not isinstance(ast, (exp.Select, exp.Union)):
            return False
        return all(not isinstance(node, _FORBIDDEN_AST_TYPES) for node in ast.walk())

    def extract_gold_tables(self, sql: str) -> list[str]:
        """Extract sorted unique physical table names referenced in SQL (excluding CTE aliases)."""
        ast = self._parse_single(sql)
        if ast is None:
            return []

        cte_names: set[str] = set()
        for cte in ast.find_all(exp.CTE):
            alias = cte.alias
            if alias:
                cte_names.add(alias.lower())

        real_tables: dict[str, str] = {}
        for table_node in ast.find_all(exp.Table):
            name = (table_node.name or "").strip()
            if not name:
                continue
            low = name.lower()
            if low in cte_names:
                continue
            if low not in real_tables:
                real_tables[low] = name

        return sorted(real_tables.values(), key=str.lower)

    def mask_sql_template(self, sql: str) -> str:
        """Canonicalize SQL into a masked structural template (<TAB>, <COL>, <LIT>)."""
        ast = self._parse_single(sql)
        if ast is None:
            # Regex fallback for unparseable strings
            fallback = re.sub(r"'[^']*'", "<LIT>", (sql or "").strip())
            fallback = re.sub(r"\b\d+(?:\.\d+)?\b", "<LIT>", fallback)
            return re.sub(r"\s+", " ", fallback).upper()

        cloned = ast.copy()

        def _mask_transform(node: Any) -> Any:
            if isinstance(node, exp.Literal):
                return exp.Var(this="<LIT>")
            if isinstance(node, exp.Table):
                return exp.Table(this=exp.Identifier(this="<TAB>", quoted=False))
            if isinstance(node, exp.Column):
                return exp.Column(this=exp.Identifier(this="<COL>", quoted=False))
            if isinstance(node, exp.TableAlias):
                return exp.TableAlias(this=exp.Identifier(this="<ALIAS>", quoted=False))
            if isinstance(node, exp.Alias):
                node.set("alias", exp.Identifier(this="<ALIAS>", quoted=False))
                return node
            return node

        masked_ast = cloned.transform(_mask_transform)
        rendered = masked_ast.sql(dialect=self.dialect)
        return re.sub(r"\s+", " ", rendered).strip()

    def analyze(self, sql: str) -> SQLTemplateAnalysis:
        """Return full structural, safety, gold-table, and masked-template analysis."""
        ast = self._parse_single(sql)
        if ast is None:
            return SQLTemplateAnalysis(
                masked_template=self.mask_sql_template(sql),
                gold_tables=[],
                has_join=False,
                has_cte=False,
                has_window=False,
                has_subquery=False,
                has_group_by=False,
                is_complex_enterprise=False,
                is_read_only_select=False,
                parse_error="Failed to parse SQL as a single valid statement.",
            )

        has_join = any(True for _ in ast.find_all(exp.Join))
        has_cte = any(True for _ in ast.find_all(exp.CTE))
        has_window = any(True for _ in ast.find_all(exp.Window))
        has_subquery = any(True for _ in ast.find_all(exp.Subquery))
        has_group_by = any(True for _ in ast.find_all(exp.Group))

        return SQLTemplateAnalysis(
            masked_template=self.mask_sql_template(sql),
            gold_tables=self.extract_gold_tables(sql),
            has_join=has_join,
            has_cte=has_cte,
            has_window=has_window,
            has_subquery=has_subquery,
            has_group_by=has_group_by,
            is_complex_enterprise=(has_join or has_cte or has_window or has_subquery),
            is_read_only_select=self.is_read_only_select(sql),
        )

    def compute_batch_repetition_penalties(
        self,
        sql_queries: list[str],
        penalty_lambda: float = 0.5,
    ) -> list[float]:
        """Compute SQL-Zero batch template repetition penalty rho(s, B) = lambda * |c| / |B|."""
        n = len(sql_queries)
        if n == 0:
            return []
        templates = [self.mask_sql_template(q) for q in sql_queries]
        counts = Counter(templates)
        return [float(penalty_lambda * (counts[t] / n)) for t in templates]

    def deduplicate_by_db_template(
        self,
        candidates: list[dict[str, Any]],
        max_per_template: int = 1,
        sql_key: str = "gold_sql",
        db_key: str = "db_id",
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Deduplicate candidate tasks to at most max_per_template per (db_id, masked_template)."""
        seen_counts: Counter[tuple[str, str]] = Counter()
        admitted: list[dict[str, Any]] = []
        unique_templates: set[str] = set()
        complex_count = 0

        for cand in candidates:
            sql_text = str(cand.get(sql_key, ""))
            db_id = str(cand.get(db_key, "default"))
            analysis = self.analyze(sql_text)
            if not analysis.is_read_only_select:
                continue

            pair_key = (db_id, analysis.masked_template)
            if seen_counts[pair_key] >= max_per_template:
                continue

            seen_counts[pair_key] += 1
            unique_templates.add(analysis.masked_template)
            if analysis.is_complex_enterprise:
                complex_count += 1

            enriched = dict(cand)
            enriched["masked_template"] = analysis.masked_template
            enriched["gold_tables"] = analysis.gold_tables
            enriched["is_complex_enterprise"] = analysis.is_complex_enterprise
            admitted.append(enriched)

        admitted_n = len(admitted)
        telemetry = {
            "total_candidates": len(candidates),
            "admitted_count": admitted_n,
            "unique_templates": len(unique_templates),
            "template_uniqueness_ratio": (
                round(len(unique_templates) / admitted_n, 4) if admitted_n > 0 else 0.0
            ),
            "complex_query_count": complex_count,
            "complex_query_ratio": (
                round(complex_count / admitted_n, 4) if admitted_n > 0 else 0.0
            ),
        }
        return admitted, telemetry
