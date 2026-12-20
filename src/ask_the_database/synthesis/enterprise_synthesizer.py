"""Offline Enterprise Task Synthesizer over Unlabeled SQLite Databases (Phase 2).

Adapts SQL-Zero's SQL-first Challenger synthesis, Masked-SQL-Template deduplication,
and solver-relative difficulty gating d(k) for AskTheDatabase's 49 unlabeled
Spider 2.0-DBT databases, guarded by:
1. Read-only AST validation & non-empty/non-constant execution filtering.
2. Bounded in-memory table-slice Mutation Equivalence (<= max_rows_per_table rows
   per gold table) to avoid cloning 300+ MB SQLite files per candidate.
3. Gold-Subgraph DDL extraction & token-budget verification (<= 2,500 tokens).
"""

from __future__ import annotations

import json
import logging
import random
import re
import sqlite3
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ask_the_database.synthesis.difficulty_gate import DifficultyGate
from ask_the_database.synthesis.sql_template_masker import SQLTemplateMasker

logger = logging.getLogger(__name__)

_NON_DETERMINISTIC_RE = re.compile(
    r"\b(RANDOM|RANDOMBLOB|CURRENT_TIMESTAMP|CURRENT_TIME|CURRENT_DATE|DATETIME\s*\(\s*'now')\b",
    re.IGNORECASE,
)


def _quote_ident(name: str) -> str:
    """Safely double-quote a SQLite identifier."""
    return '"' + name.replace('"', '""') + '"'


def _normalize_result_multiset(rows: list[tuple[Any, ...]]) -> Counter[tuple[str, ...]]:
    """Convert execution rows into a canonical order-agnostic multiset for comparison."""
    normalized: list[tuple[str, ...]] = []
    for row in rows:
        norm_cells: list[str] = []
        for val in row:
            if val is None:
                norm_cells.append("NULL")
            elif isinstance(val, float):
                norm_cells.append(f"{val:.4f}")
            else:
                norm_cells.append(str(val))
        normalized.append(tuple(norm_cells))
    return Counter(normalized)


def _execute_readonly_query(
    conn: sqlite3.Connection,
    sql: str,
    timeout_seconds: float = 3.0,
    max_rows: int = 500,
) -> tuple[bool, list[tuple[Any, ...]], str | None]:
    """Execute SQL with a wall-clock progress-handler timeout."""
    deadline = time.monotonic() + max(0.1, timeout_seconds)

    def _progress_handler() -> int:
        return 1 if time.monotonic() > deadline else 0

    conn.set_progress_handler(_progress_handler, 5000)
    try:
        cursor = conn.execute(sql)
        rows = cursor.fetchmany(max_rows)
        return True, rows, None
    except Exception as exc:
        return False, [], str(exc)
    finally:
        conn.set_progress_handler(None, 0)


@dataclass
class TableMetadata:
    """Lightweight schema metadata for a single SQLite table."""

    name: str
    ddl: str
    columns: list[tuple[str, str]]  # (col_name, col_type)
    primary_keys: list[str]
    foreign_keys: list[tuple[str, str, str]]  # (from_col, target_table, to_col)
    row_count: int


@dataclass
class BoundedMutationReport:
    """Result from bounded in-memory table-slice mutation verification."""

    verified: bool
    base_row_count: int
    slice_row_count: int
    mutations_passed: int
    num_mutations: int
    reason: str | None = None


class BoundedSliceMutationVerifier:
    """Scale-safe Mutation Equivalence verifier operating on bounded in-memory table slices.

    Avoids copying 300+ MB enterprise SQLite files K times by cloning only the
    gold-referenced tables (capped at ``max_rows_per_table`` rows) into ``:memory:``.
    """

    def __init__(
        self,
        max_rows_per_table: int = 2000,
        num_mutations: int = 3,
        timeout_seconds: float = 3.0,
        seed: int = 42,
    ) -> None:
        self.max_rows_per_table = max_rows_per_table
        self.num_mutations = num_mutations
        self.timeout_seconds = timeout_seconds
        self.seed = seed
        self.masker = SQLTemplateMasker()

    def _build_memory_slice(
        self,
        source_conn: sqlite3.Connection,
        gold_tables: list[str],
    ) -> tuple[sqlite3.Connection, dict[str, list[str]]]:
        """Copy only gold_tables schema + bounded rows into a fresh :memory: SQLite DB."""
        mem_conn = sqlite3.connect(":memory:")
        table_cols: dict[str, list[str]] = {}

        # Resolve case-insensitive table names from sqlite_master
        master_rows = source_conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL"
        ).fetchall()
        by_lower = {name.lower(): (name, ddl) for name, ddl in master_rows}

        for tbl in gold_tables:
            hit = by_lower.get(tbl.lower())
            if hit is None:
                continue
            real_name, create_ddl = hit
            mem_conn.execute(create_ddl)
            col_info = source_conn.execute(
                f"PRAGMA table_info({_quote_ident(real_name)})"
            ).fetchall()
            cols = [str(c[1]) for c in col_info]
            if not cols:
                continue
            table_cols[real_name] = cols
            rows = source_conn.execute(
                f"SELECT * FROM {_quote_ident(real_name)} LIMIT ?",
                (self.max_rows_per_table,),
            ).fetchall()
            if rows:
                placeholders = ", ".join(["?"] * len(cols))
                col_list = ", ".join(_quote_ident(c) for c in cols)
                mem_conn.executemany(
                    f"INSERT INTO {_quote_ident(real_name)} ({col_list}) VALUES ({placeholders})",
                    rows,
                )

        mem_conn.commit()
        return mem_conn, table_cols

    def verify_gold_query(
        self,
        db_path: str | Path,
        gold_sql: str,
        gold_tables: list[str] | None = None,
    ) -> BoundedMutationReport:
        """Verify gold_sql executes cleanly, returns non-empty/non-trivial rows, and survives mutations."""
        if not self.masker.is_read_only_select(gold_sql):
            return BoundedMutationReport(
                verified=False,
                base_row_count=0,
                slice_row_count=0,
                mutations_passed=0,
                num_mutations=self.num_mutations,
                reason="not_read_only_select",
            )
        if _NON_DETERMINISTIC_RE.search(gold_sql):
            return BoundedMutationReport(
                verified=False,
                base_row_count=0,
                slice_row_count=0,
                mutations_passed=0,
                num_mutations=self.num_mutations,
                reason="non_deterministic_sql",
            )

        tables = (
            gold_tables if gold_tables is not None else self.masker.extract_gold_tables(gold_sql)
        )
        if not tables:
            return BoundedMutationReport(
                verified=False,
                base_row_count=0,
                slice_row_count=0,
                mutations_passed=0,
                num_mutations=self.num_mutations,
                reason="no_referenced_tables",
            )

        db_uri = f"file:{Path(db_path).resolve()}?mode=ro"
        source_conn = sqlite3.connect(db_uri, uri=True)
        try:
            ok_base, base_rows, err = _execute_readonly_query(
                source_conn, gold_sql, timeout_seconds=self.timeout_seconds
            )
            if not ok_base:
                return BoundedMutationReport(
                    verified=False,
                    base_row_count=0,
                    slice_row_count=0,
                    mutations_passed=0,
                    num_mutations=self.num_mutations,
                    reason=f"base_exec_error:{err}",
                )
            if not base_rows:
                return BoundedMutationReport(
                    verified=False,
                    base_row_count=0,
                    slice_row_count=0,
                    mutations_passed=0,
                    num_mutations=self.num_mutations,
                    reason="empty_result_set",
                )
            # Reject trivial all-NULL single-row aggregations
            if len(base_rows) == 1 and all(cell is None for cell in base_rows[0]):
                return BoundedMutationReport(
                    verified=False,
                    base_row_count=len(base_rows),
                    slice_row_count=0,
                    mutations_passed=0,
                    num_mutations=self.num_mutations,
                    reason="all_null_result",
                )

            # Build bounded in-memory slice and verify across K mutations
            mem_conn, table_cols = self._build_memory_slice(source_conn, tables)
            try:
                ok_slice, slice_rows, slice_err = _execute_readonly_query(
                    mem_conn, gold_sql, timeout_seconds=self.timeout_seconds
                )
                if not ok_slice:
                    return BoundedMutationReport(
                        verified=False,
                        base_row_count=len(base_rows),
                        slice_row_count=0,
                        mutations_passed=0,
                        num_mutations=self.num_mutations,
                        reason=f"slice_exec_error:{slice_err}",
                    )

                rng = random.Random(self.seed)
                mutations_passed = 0
                for mut_idx in range(self.num_mutations):
                    mut_conn = sqlite3.connect(":memory:")
                    try:
                        mem_conn.backup(mut_conn)
                        # Perturb one referenced table by deterministically removing ~20% of rows
                        tbl_names = list(table_cols.keys())
                        if tbl_names:
                            target_tbl = tbl_names[mut_idx % len(tbl_names)]
                            rowids = [
                                r[0]
                                for r in mut_conn.execute(
                                    f"SELECT rowid FROM {_quote_ident(target_tbl)}"
                                ).fetchall()
                            ]
                            if len(rowids) > 2:
                                drop_k = max(1, len(rowids) // 5)
                                to_drop = rng.sample(rowids, min(drop_k, len(rowids) - 1))
                                mut_conn.executemany(
                                    f"DELETE FROM {_quote_ident(target_tbl)} WHERE rowid = ?",
                                    [(rid,) for rid in to_drop],
                                )
                                mut_conn.commit()
                        ok_m, _, _ = _execute_readonly_query(
                            mut_conn, gold_sql, timeout_seconds=self.timeout_seconds
                        )
                        if ok_m:
                            mutations_passed += 1
                    finally:
                        mut_conn.close()

                verified = mutations_passed == self.num_mutations
                return BoundedMutationReport(
                    verified=verified,
                    base_row_count=len(base_rows),
                    slice_row_count=len(slice_rows),
                    mutations_passed=mutations_passed,
                    num_mutations=self.num_mutations,
                    reason=None if verified else "mutation_execution_failure",
                )
            finally:
                mem_conn.close()
        finally:
            source_conn.close()

    def check_candidate_matches_gold(
        self,
        db_path: str | Path,
        candidate_sql: str,
        gold_sql: str,
        gold_tables: list[str] | None = None,
    ) -> bool:
        """Evaluate whether candidate_sql matches gold_sql across bounded-slice mutations."""
        if not self.masker.is_read_only_select(candidate_sql):
            return False
        tables = gold_tables or self.masker.extract_gold_tables(gold_sql)
        db_uri = f"file:{Path(db_path).resolve()}?mode=ro"
        source_conn = sqlite3.connect(db_uri, uri=True)
        try:
            mem_conn, table_cols = self._build_memory_slice(source_conn, tables)
            try:
                ok_g, g_rows, _ = _execute_readonly_query(mem_conn, gold_sql, self.timeout_seconds)
                ok_c, c_rows, _ = _execute_readonly_query(
                    mem_conn, candidate_sql, self.timeout_seconds
                )
                if not (ok_g and ok_c):
                    return False
                if _normalize_result_multiset(g_rows) != _normalize_result_multiset(c_rows):
                    return False

                rng = random.Random(self.seed)
                for mut_idx in range(self.num_mutations):
                    mut_conn = sqlite3.connect(":memory:")
                    try:
                        mem_conn.backup(mut_conn)
                        tbl_names = list(table_cols.keys())
                        if tbl_names:
                            target_tbl = tbl_names[mut_idx % len(tbl_names)]
                            rowids = [
                                r[0]
                                for r in mut_conn.execute(
                                    f"SELECT rowid FROM {_quote_ident(target_tbl)}"
                                ).fetchall()
                            ]
                            if len(rowids) > 2:
                                drop_k = max(1, len(rowids) // 5)
                                to_drop = rng.sample(rowids, min(drop_k, len(rowids) - 1))
                                mut_conn.executemany(
                                    f"DELETE FROM {_quote_ident(target_tbl)} WHERE rowid = ?",
                                    [(rid,) for rid in to_drop],
                                )
                                mut_conn.commit()
                        ok_gm, gm_rows, _ = _execute_readonly_query(
                            mut_conn, gold_sql, self.timeout_seconds
                        )
                        ok_cm, cm_rows, _ = _execute_readonly_query(
                            mut_conn, candidate_sql, self.timeout_seconds
                        )
                        if not (ok_gm and ok_cm):
                            return False
                        if _normalize_result_multiset(gm_rows) != _normalize_result_multiset(
                            cm_rows
                        ):
                            return False
                    finally:
                        mut_conn.close()
                return True
            finally:
                mem_conn.close()
        finally:
            source_conn.close()


class SubgraphSchemaSampler:
    """Inspects SQLite catalogs and samples connected table subgraphs with compact DDL."""

    def inspect_database(self, db_path: str | Path) -> dict[str, TableMetadata]:
        """Extract table schemas, column types, foreign keys, and row counts from SQLite."""
        db_uri = f"file:{Path(db_path).resolve()}?mode=ro"
        conn = sqlite3.connect(db_uri, uri=True)
        try:
            tables: dict[str, TableMetadata] = {}
            rows = conn.execute(
                "SELECT name, sql FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL "
                "ORDER BY name"
            ).fetchall()
            for name, ddl in rows:
                col_rows = conn.execute(f"PRAGMA table_info({_quote_ident(name)})").fetchall()
                columns = [(str(c[1]), str(c[2] or "TEXT").upper()) for c in col_rows]
                pks = [str(c[1]) for c in col_rows if c[5]]
                fk_rows = conn.execute(f"PRAGMA foreign_key_list({_quote_ident(name)})").fetchall()
                fks = [
                    (str(fk[3]), str(fk[2]), str(fk[4]))
                    for fk in fk_rows
                    if fk[2] and fk[3] and fk[4]
                ]
                try:
                    cnt = int(
                        conn.execute(f"SELECT COUNT(*) FROM {_quote_ident(name)}").fetchone()[0]
                    )
                except Exception:
                    cnt = 0
                tables[str(name)] = TableMetadata(
                    name=str(name),
                    ddl=str(ddl).strip(),
                    columns=columns,
                    primary_keys=pks,
                    foreign_keys=fks,
                    row_count=cnt,
                )
            return tables
        finally:
            conn.close()

    def find_join_edges(self, tables: dict[str, TableMetadata]) -> list[tuple[str, str, str, str]]:
        """Discover explicit FK edges plus inferred shared-key join edges (t1, col1, t2, col2)."""
        edges: list[tuple[str, str, str, str]] = []
        seen: set[tuple[str, str, str, str]] = set()
        name_lookup = {k.lower(): k for k in tables}

        # 1. Explicit foreign keys
        for t_name, meta in tables.items():
            for from_col, target_tbl, to_col in meta.foreign_keys:
                real_target = name_lookup.get(target_tbl.lower())
                if real_target and real_target != t_name:
                    edge = (t_name, from_col, real_target, to_col)
                    if edge not in seen:
                        seen.add(edge)
                        edges.append(edge)

        # 2. Inferred shared ID columns (common in dbt models without enforced SQLite FKs)
        col_to_tables: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for t_name, meta in tables.items():
            if meta.row_count == 0:
                continue
            for col_name, _ in meta.columns:
                low = col_name.lower()
                if (
                    low == "id"
                    or low.endswith("_id")
                    or low.endswith("_key")
                    or low.endswith("_code")
                ):
                    col_to_tables[low].append((t_name, col_name))

        for _, occurrences in col_to_tables.items():
            if 2 <= len(occurrences) <= 8:
                for i in range(len(occurrences)):
                    for j in range(i + 1, len(occurrences)):
                        t1, c1 = occurrences[i]
                        t2, c2 = occurrences[j]
                        if t1 != t2:
                            edge = (t1, c1, t2, c2)
                            if edge not in seen:
                                seen.add(edge)
                                edges.append(edge)

        return edges

    def format_subgraph_ddl(
        self,
        tables: dict[str, TableMetadata],
        selected_tables: list[str],
    ) -> str:
        """Render compact DDL string for only the selected gold-subgraph tables."""
        by_lower = {k.lower(): v for k, v in tables.items()}
        blocks: list[str] = []
        for tbl in selected_tables:
            meta = by_lower.get(tbl.lower())
            if meta is not None:
                blocks.append(meta.ddl)
        return "\n\n".join(blocks)

    def format_subgraph_sample_rows(
        self,
        db_path: str | Path,
        tables: dict[str, TableMetadata],
        selected_tables: list[str],
        max_rows: int = 2,
        max_cols: int = 10,
        max_val_chars: int = 36,
    ) -> str:
        """Render compact sample rows for selected tables to ground neural Challenger queries."""
        by_lower = {k.lower(): v for k, v in tables.items()}
        db_uri = f"file:{Path(db_path).resolve()}?mode=ro"
        blocks: list[str] = []
        try:
            conn = sqlite3.connect(db_uri, uri=True)
        except Exception:
            return ""
        try:
            for tbl in selected_tables:
                meta = by_lower.get(tbl.lower())
                if meta is None or not meta.columns:
                    continue
                col_names = [c for c, _ in meta.columns[:max_cols]]
                col_sql = ", ".join(_quote_ident(c) for c in col_names)
                ok, rows, _ = _execute_readonly_query(
                    conn,
                    f"SELECT {col_sql} FROM {_quote_ident(meta.name)} LIMIT {max(1, max_rows)}",
                    timeout_seconds=1.0,
                    max_rows=max(1, max_rows),
                )
                if not ok or not rows:
                    continue
                formatted_rows: list[str] = []
                for r in rows:
                    pairs: list[str] = []
                    for c_name, val in zip(col_names, r, strict=False):
                        if val is None:
                            s_val = "NULL"
                        else:
                            s_val = str(val).replace("\n", " ").strip()
                            if len(s_val) > max_val_chars:
                                s_val = s_val[:max_val_chars] + "..."
                        pairs.append(f"{c_name}={s_val}")
                    formatted_rows.append("  (" + ", ".join(pairs) + ")")
                blocks.append(f"-- Sample rows from {meta.name}:\n" + "\n".join(formatted_rows))
        finally:
            conn.close()
        return "\n".join(blocks)


def _is_numeric_type(col_type: str) -> bool:
    upper = col_type.upper()
    return any(tok in upper for tok in ("INT", "REAL", "FLOA", "DOUB", "NUM", "DEC"))


def _is_text_type(col_type: str) -> bool:
    upper = col_type.upper()
    return (
        any(tok in upper for tok in ("CHAR", "TEXT", "CLOB", "STR", "DATE", "TIME")) or upper == ""
    )


class EnterpriseTaskSynthesizer:
    """Autonomous offline task synthesizer over unlabeled enterprise SQLite databases."""

    def __init__(
        self,
        databases_dir: str | Path = "data/databases/spider2_dbt",
        max_ddl_tokens: int = 2500,
        max_rows_per_slice: int = 2000,
        num_mutations: int = 3,
        seed: int = 42,
        difficulty_rollouts: int = 5,
    ) -> None:
        self.databases_dir = Path(databases_dir)
        self.max_ddl_tokens = max_ddl_tokens
        self.seed = seed
        self.masker = SQLTemplateMasker()
        self.difficulty_gate = DifficultyGate(num_rollouts=difficulty_rollouts)
        self.mutation_verifier = BoundedSliceMutationVerifier(
            max_rows_per_table=max_rows_per_slice,
            num_mutations=num_mutations,
            seed=seed,
        )
        self.sampler = SubgraphSchemaSampler()

    def discover_databases(self, max_databases: int | None = None) -> list[tuple[str, Path]]:
        """Discover valid enterprise SQLite database files under databases_dir.

        Excludes benchmark evaluation/solution fixture directories (``tests/``,
        ``solution/``, ``solutions/``) and ``gold.sqlite`` / ``gold.db`` files, and
        deduplicates duplicate stems (e.g. ``recharge/recharge.sqlite`` vs
        ``recharge002/environment/dbt_project/recharge.sqlite``) so each distinct
        enterprise schema is synthesized once cleanly.
        """
        if not self.databases_dir.exists():
            return []

        excluded_dir_names = {"tests", "test", "solution", "solutions", "gold", "__pycache__"}
        excluded_stems = {"gold", "expected", "solution"}

        found: list[tuple[str, Path]] = []
        for pattern in ("**/*.sqlite", "**/*.db"):
            for p in sorted(self.databases_dir.glob(pattern)):
                if not p.is_file():
                    continue
                rel_parts = {part.lower() for part in p.relative_to(self.databases_dir).parts[:-1]}
                if rel_parts & excluded_dir_names:
                    continue
                if p.stem.lower() in excluded_stems:
                    continue
                found.append((p.stem, p))

        # Deduplicate by lowercase db_id stem (preferring shallower / cleaner paths first)
        found.sort(key=lambda pair: (len(pair[1].parts), str(pair[1])))
        seen_stems: set[str] = set()
        ordered: list[tuple[str, Path]] = []
        for db_id, p in found:
            low = db_id.lower()
            if low in seen_stems:
                continue
            seen_stems.add(low)
            ordered.append((db_id, p))

        ordered.sort(key=lambda pair: pair[0].lower())
        if max_databases is not None and max_databases > 0:
            ordered = ordered[:max_databases]
        return ordered

    def _generate_catalog_candidates(
        self,
        db_id: str,
        db_path: Path,
        tables: dict[str, TableMetadata],
        max_candidates_per_db: int = 36,
    ) -> list[dict[str, Any]]:
        """Synthesize structurally diverse SQL-first enterprise tasks from real DB catalog metadata."""
        candidates: list[dict[str, Any]] = []
        non_empty_tables = [m for m in tables.values() if m.row_count > 0 and m.columns]
        if not non_empty_tables:
            return candidates

        edges = self.sampler.find_join_edges(tables)
        rng = random.Random(self.seed + hash(db_id) % 10000)
        if len(edges) > 1:
            edges = list(edges)
            rng.shuffle(edges)

        # 0. Three-table chained JOIN when a 2-hop edge path exists (t1 -- t2 -- t3)
        adj: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        for t1_name, c1, t2_name, c2 in edges:
            adj[t1_name].append((c1, t2_name, c2))
            adj[t2_name].append((c2, t1_name, c1))

        three_table_added = 0
        for hub_name, neighbors in adj.items():
            if three_table_added >= 2 or len(neighbors) < 2:
                continue
            (hub_c1, left_name, left_c), (hub_c2, right_name, right_c) = neighbors[0], neighbors[1]
            if left_name == right_name:
                continue
            t_left = tables[left_name]
            t_right = tables[right_name]
            g_cols = [c for c, typ in t_left.columns if _is_text_type(typ)]
            n_cols = [c for c, typ in t_right.columns if _is_numeric_type(typ)]
            if g_cols and n_cols:
                g_c, n_c = g_cols[0], n_cols[0]
                sql_3way = (
                    f"SELECT t1.{_quote_ident(g_c)}, COUNT(DISTINCT t2.{_quote_ident(hub_c2)}) AS linked_entities, "
                    f"SUM(t3.{_quote_ident(n_c)}) AS total_metric "
                    f"FROM {_quote_ident(left_name)} AS t1 "
                    f"JOIN {_quote_ident(hub_name)} AS t2 ON t1.{_quote_ident(left_c)} = t2.{_quote_ident(hub_c1)} "
                    f"JOIN {_quote_ident(right_name)} AS t3 ON t2.{_quote_ident(hub_c2)} = t3.{_quote_ident(right_c)} "
                    f"WHERE t1.{_quote_ident(g_c)} IS NOT NULL "
                    f"GROUP BY t1.{_quote_ident(g_c)} "
                    f"ORDER BY total_metric DESC LIMIT 10"
                )
                candidates.append(
                    {
                        "db_id": db_id,
                        "db_path": str(db_path),
                        "question": (
                            f"Across {left_name.replace('_', ' ')}, {hub_name.replace('_', ' ')}, and "
                            f"{right_name.replace('_', ' ')}, compute the distinct linked count and total "
                            f"{n_c.replace('_', ' ')} per {g_c.replace('_', ' ')} (top 10)."
                        ),
                        "gold_sql": sql_3way,
                        "complexity_tier": "three_table_join_agg",
                        "origin": "catalog",
                    }
                )
                three_table_added += 1

        # 1. Multi-table JOIN + CTE + Window + LEFT JOIN + EXISTS analytical families
        for edge_idx, (t1_name, c1, t2_name, c2) in enumerate(edges[: max_candidates_per_db // 2]):
            t1 = tables[t1_name]
            t2 = tables[t2_name]
            group_cols = [
                c for c, typ in t1.columns if _is_text_type(typ) and c.lower() != c1.lower()
            ]
            num_cols = [
                c for c, typ in t2.columns if _is_numeric_type(typ) and c.lower() != c2.lower()
            ]

            if group_cols and num_cols:
                g_col = group_cols[edge_idx % len(group_cols)]
                n_col = num_cols[edge_idx % len(num_cols)]

                # 1a. INNER JOIN + GROUP BY + SUM + COUNT
                sql_join_agg = (
                    f"SELECT t1.{_quote_ident(g_col)}, SUM(t2.{_quote_ident(n_col)}) AS total_val, "
                    f"COUNT(*) AS record_count "
                    f"FROM {_quote_ident(t1_name)} AS t1 "
                    f"JOIN {_quote_ident(t2_name)} AS t2 ON t1.{_quote_ident(c1)} = t2.{_quote_ident(c2)} "
                    f"WHERE t1.{_quote_ident(g_col)} IS NOT NULL "
                    f"GROUP BY t1.{_quote_ident(g_col)} "
                    f"ORDER BY total_val DESC LIMIT 10"
                )
                candidates.append(
                    {
                        "db_id": db_id,
                        "db_path": str(db_path),
                        "question": (
                            f"For each {g_col.replace('_', ' ')} in {t1_name.replace('_', ' ')}, "
                            f"what are the total {n_col.replace('_', ' ')} and matching record count "
                            f"from {t2_name.replace('_', ' ')}, ordered by highest total (top 10)?"
                        ),
                        "gold_sql": sql_join_agg,
                        "complexity_tier": "join_aggregation",
                        "origin": "catalog",
                    }
                )

                # 1b. CTE + above-average filter over joined tables
                sql_cte = (
                    f"WITH grouped_metrics AS ("
                    f"SELECT t1.{_quote_ident(g_col)} AS grp, AVG(t2.{_quote_ident(n_col)}) AS avg_val "
                    f"FROM {_quote_ident(t1_name)} AS t1 "
                    f"JOIN {_quote_ident(t2_name)} AS t2 ON t1.{_quote_ident(c1)} = t2.{_quote_ident(c2)} "
                    f"WHERE t2.{_quote_ident(n_col)} IS NOT NULL "
                    f"GROUP BY t1.{_quote_ident(g_col)}) "
                    f"SELECT grp, avg_val FROM grouped_metrics "
                    f"WHERE avg_val >= (SELECT AVG(avg_val) FROM grouped_metrics) "
                    f"ORDER BY avg_val DESC LIMIT 15"
                )
                candidates.append(
                    {
                        "db_id": db_id,
                        "db_path": str(db_path),
                        "question": (
                            f"Which {g_col.replace('_', ' ')} categories in {t1_name.replace('_', ' ')} "
                            f"have an average {n_col.replace('_', ' ')} in {t2_name.replace('_', ' ')} "
                            f"at or above the overall category average? Return up to 15 ordered highest first."
                        ),
                        "gold_sql": sql_cte,
                        "complexity_tier": "cte_join_subquery",
                        "origin": "catalog",
                    }
                )

                # 1c. LEFT JOIN + COALESCE + COUNT(DISTINCT)
                sql_left_coalesce = (
                    f"SELECT t1.{_quote_ident(g_col)}, "
                    f"COALESCE(SUM(t2.{_quote_ident(n_col)}), 0) AS total_metric, "
                    f"COUNT(DISTINCT t2.{_quote_ident(c2)}) AS matched_keys "
                    f"FROM {_quote_ident(t1_name)} AS t1 "
                    f"LEFT JOIN {_quote_ident(t2_name)} AS t2 ON t1.{_quote_ident(c1)} = t2.{_quote_ident(c2)} "
                    f"WHERE t1.{_quote_ident(g_col)} IS NOT NULL "
                    f"GROUP BY t1.{_quote_ident(g_col)} "
                    f"ORDER BY matched_keys DESC, total_metric DESC LIMIT 12"
                )
                candidates.append(
                    {
                        "db_id": db_id,
                        "db_path": str(db_path),
                        "question": (
                            f"Including unmatched records from {t1_name.replace('_', ' ')}, show each "
                            f"{g_col.replace('_', ' ')} with its coalesced total {n_col.replace('_', ' ')} "
                            f"and distinct linked keys from {t2_name.replace('_', ' ')} (top 12)."
                        ),
                        "gold_sql": sql_left_coalesce,
                        "complexity_tier": "left_join_coalesce",
                        "origin": "catalog",
                    }
                )

                # 1d. CTE + DENSE_RANK window over joined totals
                sql_join_rank = (
                    f"WITH agg AS ("
                    f"SELECT t1.{_quote_ident(g_col)} AS category, "
                    f"MIN(t2.{_quote_ident(n_col)}) AS min_v, MAX(t2.{_quote_ident(n_col)}) AS max_v, "
                    f"SUM(t2.{_quote_ident(n_col)}) AS sum_v "
                    f"FROM {_quote_ident(t1_name)} AS t1 "
                    f"JOIN {_quote_ident(t2_name)} AS t2 ON t1.{_quote_ident(c1)} = t2.{_quote_ident(c2)} "
                    f"WHERE t1.{_quote_ident(g_col)} IS NOT NULL AND t2.{_quote_ident(n_col)} IS NOT NULL "
                    f"GROUP BY t1.{_quote_ident(g_col)}) "
                    f"SELECT category, min_v, max_v, sum_v, "
                    f"DENSE_RANK() OVER (ORDER BY sum_v DESC) AS rank_pos "
                    f"FROM agg ORDER BY rank_pos ASC LIMIT 10"
                )
                candidates.append(
                    {
                        "db_id": db_id,
                        "db_path": str(db_path),
                        "question": (
                            f"Rank {g_col.replace('_', ' ')} categories from {t1_name.replace('_', ' ')} "
                            f"by total {n_col.replace('_', ' ')} in {t2_name.replace('_', ' ')}, "
                            f"including min, max, sum, and dense rank (top 10)."
                        ),
                        "gold_sql": sql_join_rank,
                        "complexity_tier": "cte_join_dense_rank",
                        "origin": "catalog",
                    }
                )
            elif group_cols:
                g_col = group_cols[0]
                sql_join_cnt = (
                    f"SELECT t1.{_quote_ident(g_col)}, COUNT(*) AS matched_rows "
                    f"FROM {_quote_ident(t1_name)} AS t1 "
                    f"JOIN {_quote_ident(t2_name)} AS t2 ON t1.{_quote_ident(c1)} = t2.{_quote_ident(c2)} "
                    f"GROUP BY t1.{_quote_ident(g_col)} "
                    f"HAVING COUNT(*) >= 1 ORDER BY matched_rows DESC LIMIT 10"
                )
                candidates.append(
                    {
                        "db_id": db_id,
                        "db_path": str(db_path),
                        "question": (
                            f"List the top 10 {g_col.replace('_', ' ')} values in {t1_name.replace('_', ' ')} "
                            f"by number of linked rows in {t2_name.replace('_', ' ')}."
                        ),
                        "gold_sql": sql_join_cnt,
                        "complexity_tier": "join_having",
                        "origin": "catalog",
                    }
                )

                # EXISTS semi-join relational filter
                sql_exists = (
                    f"SELECT DISTINCT t1.{_quote_ident(g_col)} "
                    f"FROM {_quote_ident(t1_name)} AS t1 "
                    f"WHERE t1.{_quote_ident(g_col)} IS NOT NULL AND EXISTS ("
                    f"SELECT 1 FROM {_quote_ident(t2_name)} AS t2 "
                    f"WHERE t2.{_quote_ident(c2)} = t1.{_quote_ident(c1)}) "
                    f"ORDER BY t1.{_quote_ident(g_col)} ASC LIMIT 20"
                )
                candidates.append(
                    {
                        "db_id": db_id,
                        "db_path": str(db_path),
                        "question": (
                            f"Which distinct {g_col.replace('_', ' ')} values in {t1_name.replace('_', ' ')} "
                            f"have at least one matching record in {t2_name.replace('_', ' ')}? "
                            f"Return up to 20 sorted alphabetically."
                        ),
                        "gold_sql": sql_exists,
                        "complexity_tier": "exists_semijoin",
                        "origin": "catalog",
                    }
                )

        # 2. Single-table analytical Window, CTE, CASE WHEN, Derived Table, and GROUP BY HAVING families
        for tbl_idx, meta in enumerate(non_empty_tables):
            if len(candidates) >= max_candidates_per_db:
                break
            text_cols = [c for c, typ in meta.columns if _is_text_type(typ)]
            num_cols = [c for c, typ in meta.columns if _is_numeric_type(typ)]
            t_q = _quote_ident(meta.name)
            t_label = meta.name.replace("_", " ")

            if text_cols and num_cols:
                cat_c = text_cols[tbl_idx % len(text_cols)]
                num_c = num_cols[tbl_idx % len(num_cols)]

                # 2a. Window RANK() per partition
                sql_win = (
                    f"WITH ranked AS ("
                    f"SELECT {_quote_ident(cat_c)}, {_quote_ident(num_c)}, "
                    f"RANK() OVER (PARTITION BY {_quote_ident(cat_c)} ORDER BY {_quote_ident(num_c)} DESC) AS rnk "
                    f"FROM {t_q} WHERE {_quote_ident(cat_c)} IS NOT NULL AND {_quote_ident(num_c)} IS NOT NULL) "
                    f"SELECT {_quote_ident(cat_c)}, {_quote_ident(num_c)} FROM ranked "
                    f"WHERE rnk = 1 ORDER BY {_quote_ident(num_c)} DESC LIMIT 10"
                )
                candidates.append(
                    {
                        "db_id": db_id,
                        "db_path": str(db_path),
                        "question": (
                            f"For each {cat_c.replace('_', ' ')} in {t_label}, find the highest "
                            f"{num_c.replace('_', ' ')} value and return the top 10 results."
                        ),
                        "gold_sql": sql_win,
                        "complexity_tier": "window_cte",
                        "origin": "catalog",
                    }
                )

                # 2b. GROUP BY + HAVING aggregate comparison
                sql_grp = (
                    f"SELECT {_quote_ident(cat_c)}, COUNT(*) AS n_rows, "
                    f"AVG({_quote_ident(num_c)}) AS mean_val, MAX({_quote_ident(num_c)}) AS max_val "
                    f"FROM {t_q} WHERE {_quote_ident(cat_c)} IS NOT NULL "
                    f"GROUP BY {_quote_ident(cat_c)} HAVING COUNT(*) >= 1 "
                    f"ORDER BY mean_val DESC LIMIT 10"
                )
                candidates.append(
                    {
                        "db_id": db_id,
                        "db_path": str(db_path),
                        "question": (
                            f"Compute the row count, average {num_c.replace('_', ' ')}, and maximum "
                            f"{num_c.replace('_', ' ')} grouped by {cat_c.replace('_', ' ')} in {t_label}, "
                            f"returning the top 10 by average."
                        ),
                        "gold_sql": sql_grp,
                        "complexity_tier": "group_by_having",
                        "origin": "catalog",
                    }
                )

                # 2c. CASE WHEN above/below overall average bucketing
                sql_case_bucket = (
                    f"SELECT CASE WHEN {_quote_ident(num_c)} >= "
                    f"(SELECT AVG({_quote_ident(num_c)}) FROM {t_q} WHERE {_quote_ident(num_c)} IS NOT NULL) "
                    f"THEN 'above_or_equal_avg' ELSE 'below_avg' END AS tier_bucket, "
                    f"COUNT(*) AS row_cnt, SUM({_quote_ident(num_c)}) AS bucket_sum "
                    f"FROM {t_q} WHERE {_quote_ident(num_c)} IS NOT NULL "
                    f"GROUP BY tier_bucket ORDER BY row_cnt DESC"
                )
                candidates.append(
                    {
                        "db_id": db_id,
                        "db_path": str(db_path),
                        "question": (
                            f"Segment rows in {t_label} into above-or-equal vs below overall average "
                            f"{num_c.replace('_', ' ')}, returning row counts and sum per tier."
                        ),
                        "gold_sql": sql_case_bucket,
                        "complexity_tier": "case_when_subquery",
                        "origin": "catalog",
                    }
                )

                # 2d. Derived table in FROM + cumulative running SUM window
                sql_running = (
                    f"SELECT grp, grp_total, "
                    f"SUM(grp_total) OVER (ORDER BY grp_total DESC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_total "
                    f"FROM (SELECT {_quote_ident(cat_c)} AS grp, SUM({_quote_ident(num_c)}) AS grp_total "
                    f"FROM {t_q} WHERE {_quote_ident(cat_c)} IS NOT NULL AND {_quote_ident(num_c)} IS NOT NULL "
                    f"GROUP BY {_quote_ident(cat_c)}) AS sub "
                    f"ORDER BY grp_total DESC LIMIT 10"
                )
                candidates.append(
                    {
                        "db_id": db_id,
                        "db_path": str(db_path),
                        "question": (
                            f"Compute the total {num_c.replace('_', ' ')} per {cat_c.replace('_', ' ')} "
                            f"in {t_label} along with its cumulative running total ordered from largest to smallest (top 10)."
                        ),
                        "gold_sql": sql_running,
                        "complexity_tier": "derived_running_window",
                        "origin": "catalog",
                    }
                )

                # 2e. ROW_NUMBER() bottom-1 (minimum) per partition
                sql_row_num = (
                    f"WITH ordered AS ("
                    f"SELECT {_quote_ident(cat_c)}, {_quote_ident(num_c)}, "
                    f"ROW_NUMBER() OVER (PARTITION BY {_quote_ident(cat_c)} ORDER BY {_quote_ident(num_c)} ASC) AS rn "
                    f"FROM {t_q} WHERE {_quote_ident(cat_c)} IS NOT NULL AND {_quote_ident(num_c)} IS NOT NULL) "
                    f"SELECT {_quote_ident(cat_c)}, {_quote_ident(num_c)} FROM ordered "
                    f"WHERE rn = 1 ORDER BY {_quote_ident(num_c)} ASC LIMIT 10"
                )
                candidates.append(
                    {
                        "db_id": db_id,
                        "db_path": str(db_path),
                        "question": (
                            f"For each {cat_c.replace('_', ' ')} in {t_label}, find the lowest "
                            f"{num_c.replace('_', ' ')} and list the 10 smallest results."
                        ),
                        "gold_sql": sql_row_num,
                        "complexity_tier": "row_number_min_cte",
                        "origin": "catalog",
                    }
                )
            elif len(num_cols) >= 2:
                n1, n2 = num_cols[0], num_cols[1]
                sql_sub = (
                    f"SELECT {_quote_ident(n1)}, {_quote_ident(n2)} FROM {t_q} "
                    f"WHERE {_quote_ident(n2)} > (SELECT AVG({_quote_ident(n2)}) FROM {t_q}) "
                    f"ORDER BY {_quote_ident(n2)} DESC LIMIT 10"
                )
                candidates.append(
                    {
                        "db_id": db_id,
                        "db_path": str(db_path),
                        "question": (
                            f"Find the top 10 records in {t_label} whose {n2.replace('_', ' ')} "
                            f"exceeds the table average, returning {n1.replace('_', ' ')} and {n2.replace('_', ' ')}."
                        ),
                        "gold_sql": sql_sub,
                        "complexity_tier": "scalar_subquery",
                        "origin": "catalog",
                    }
                )
            elif len(text_cols) >= 2:
                c0, c1 = text_cols[0], text_cols[1]
                sql_card = (
                    f"SELECT {_quote_ident(c0)}, COUNT(DISTINCT {_quote_ident(c1)}) AS distinct_vals, "
                    f"COUNT(*) AS total_rows FROM {t_q} "
                    f"WHERE {_quote_ident(c0)} IS NOT NULL "
                    f"GROUP BY {_quote_ident(c0)} ORDER BY distinct_vals DESC, total_rows DESC LIMIT 10"
                )
                candidates.append(
                    {
                        "db_id": db_id,
                        "db_path": str(db_path),
                        "question": (
                            f"For each {c0.replace('_', ' ')} in {t_label}, how many distinct "
                            f"{c1.replace('_', ' ')} values and total rows exist (top 10)?"
                        ),
                        "gold_sql": sql_card,
                        "complexity_tier": "distinct_cardinality",
                        "origin": "catalog",
                    }
                )
            elif text_cols:
                c0 = text_cols[0]
                sql_dist = (
                    f"SELECT {_quote_ident(c0)}, COUNT(*) AS freq FROM {t_q} "
                    f"WHERE {_quote_ident(c0)} IS NOT NULL "
                    f"GROUP BY {_quote_ident(c0)} ORDER BY freq DESC LIMIT 10"
                )
                candidates.append(
                    {
                        "db_id": db_id,
                        "db_path": str(db_path),
                        "question": (
                            f"What are the 10 most frequent {c0.replace('_', ' ')} values in {t_label} "
                            f"along with their occurrence counts?"
                        ),
                        "gold_sql": sql_dist,
                        "complexity_tier": "frequency_group",
                        "origin": "catalog",
                    }
                )

        return candidates[:max_candidates_per_db]

    def _generate_neural_candidates(
        self,
        db_id: str,
        db_path: Path,
        tables: dict[str, TableMetadata],
        pipeline: Any,
        num_proposals: int = 20,
    ) -> list[dict[str, Any]]:
        """Use a protocol-aligned neural Challenger checkpoint to propose SQL-first (s_gold, q_NL) tasks."""
        non_empty = [m for m in tables.values() if m.row_count > 0 and m.columns]
        if not non_empty:
            return []

        edges = self.sampler.find_join_edges(tables)
        # Pre-compute 2-hop 3-table connected subgraphs when available
        three_table_groups: list[list[str]] = []
        adj: dict[str, list[str]] = defaultdict(list)
        for t1, _, t2, _ in edges:
            if t2 not in adj[t1]:
                adj[t1].append(t2)
            if t1 not in adj[t2]:
                adj[t2].append(t1)
        for hub, nbrs in adj.items():
            if len(nbrs) >= 2:
                three_table_groups.append([nbrs[0], hub, nbrs[1]])

        rng = random.Random(self.seed + hash(db_id) % 10000)
        proposals: list[dict[str, Any]] = []
        tiers = [
            "multi-table INNER JOIN with GROUP BY and SUM/AVG aggregation",
            "LEFT JOIN with COALESCE and conditional COUNT(CASE WHEN ...)",
            "CTE (WITH clause) computing per-group share-of-total or ratio",
            "two-stage chained CTE (WITH cte1 AS (...), cte2 AS (...))",
            "window function RANK() or DENSE_RANK() partitioned by category",
            "window function running SUM() or moving AVG() with ORDER BY",
            "scalar or correlated subquery comparison in WHERE",
            "GROUP BY with HAVING aggregate filter and multi-column ORDER BY",
            "CASE WHEN bucketed segmentation with counts and percentages",
            "multi-table JOIN with COUNT(DISTINCT ...) and MIN/MAX range",
            "EXISTS or NOT EXISTS relational filter across two tables",
            "CTE with ROW_NUMBER() or LAG() top-N per group",
            "derived table subquery in FROM clause with outer aggregation",
            "safe division ratio using NULLIF and ROUND over grouped metrics",
        ]

        for idx in range(num_proposals):
            if three_table_groups and idx % 4 == 0:
                selected = three_table_groups[(idx // 4) % len(three_table_groups)]
            elif edges and idx % 3 != 2:
                t1, _, t2, _ = edges[idx % len(edges)]
                selected = [t1, t2]
            else:
                sample_k = min(3 if idx % 2 == 0 else 2, len(non_empty))
                selected = [m.name for m in rng.sample(non_empty, sample_k)]

            ddl_block = self.sampler.format_subgraph_ddl(tables, selected)
            sample_block = self.sampler.format_subgraph_sample_rows(
                db_path=db_path,
                tables=tables,
                selected_tables=selected,
                max_rows=2,
            )
            tier = tiers[idx % len(tiers)]
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are an enterprise SQLite Challenger. Given SQLite DDL and sample rows, "
                        "generate ONE realistic business-analytics read-only SQLite SELECT query "
                        "and its corresponding natural-language question (do not copy raw SQL syntax "
                        "into the question). Strict rules:\n"
                        "1. Use ONLY exact table and column names present in the DDL below.\n"
                        "2. Always qualify column names with table aliases in JOINs (e.g., t1.id) to avoid ambiguous columns.\n"
                        '3. Double-quote reserved identifiers (e.g., "order", "transaction", "group", "index").\n'
                        "4. Use SQLite-compatible functions ONLY (no RAND, ILIKE, DATE_TRUNC, QUALIFY).\n"
                        "5. Ensure the query returns at least one non-NULL row based on the sample rows shown.\n"
                        'Return ONLY a JSON object: {"gold_sql": "...", "question": "..."}.'
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Database: {db_id}\nTarget SQL pattern: {tier}\n\n"
                        f"Schema DDL:\n{ddl_block}\n\n"
                        f"{sample_block}\n\n"
                        "Generate a distinct, non-empty read-only SQLite analytical query and its business question."
                    ),
                },
            ]
            try:
                raw_out = pipeline.generate_step(
                    messages=messages,
                    do_sample=True,
                    temperature=0.85,
                )
                match = re.search(r"\{.*\}", raw_out, re.DOTALL)
                if not match:
                    continue
                parsed = json.loads(match.group(0))
                gold_sql = str(parsed.get("gold_sql", "")).strip()
                # Strip accidental markdown code fences or trailing semicolons
                gold_sql = re.sub(r"^```(?:sql)?\s*", "", gold_sql, flags=re.IGNORECASE)
                gold_sql = re.sub(r"\s*```$", "", gold_sql).strip().rstrip(";").strip()
                question = str(parsed.get("question", "")).strip()
                if gold_sql and question:
                    proposals.append(
                        {
                            "db_id": db_id,
                            "db_path": str(db_path),
                            "question": question,
                            "gold_sql": gold_sql,
                            "complexity_tier": tier,
                            "origin": "neural",
                        }
                    )
            except Exception as exc:
                logger.debug(
                    "Skipping unparseable neural Challenger proposal on %s: %s", db_id, exc
                )
        return proposals

    def _score_solver_difficulty(
        self,
        cand: dict[str, Any],
        pipeline: Any | None,
        num_rollouts: int = 5,
    ) -> tuple[int, float, str, bool]:
        """Run n=5 solver rollouts against bounded-slice mutations to compute SQL-Zero d(k)."""
        if pipeline is None:
            # Offline catalog synthesis without live neural solver: assign nominal moderate score
            return 1, 1.0, "hard_yet_solvable", True

        matches = 0
        messages = [
            {
                "role": "system",
                "content": "You are a Text-to-SQL agent. Output the SQL query inside <final_answer>...</final_answer>.",
            },
            {
                "role": "user",
                "content": f"Database: {cand['db_id']}\nQuestion: {cand['question']}",
            },
        ]
        for _ in range(num_rollouts):
            try:
                raw = pipeline.generate_step(messages=messages, do_sample=True, temperature=0.7)
                m = re.search(r"<final_answer>(.*?)</final_answer>", raw, re.DOTALL | re.IGNORECASE)
                pred_sql = (m.group(1) if m else raw).strip()
                if self.mutation_verifier.check_candidate_matches_gold(
                    db_path=cand["db_path"],
                    candidate_sql=pred_sql,
                    gold_sql=cand["gold_sql"],
                    gold_tables=cand.get("gold_tables"),
                ):
                    matches += 1
            except Exception:
                continue

        res = self.difficulty_gate.evaluate(num_matches=matches, num_rollouts=num_rollouts)
        return matches, res.difficulty_reward, res.bucket, res.admitted

    def synthesize(
        self,
        output_jsonl: str | Path = "data/processed/enterprise_synthesized.jsonl",
        summary_json: str | Path = "results/enterprise_synthesis_summary.json",
        mode: str = "hybrid",
        model_path: str | None = None,
        max_databases: int | None = None,
        max_candidates_per_db: int = 36,
        neural_proposals_per_db: int = 20,
        run_solver_difficulty_gate: bool = False,
        max_per_template: int = 1,
        max_per_global_template: int | None = 4,
    ) -> dict[str, Any]:
        """Execute full offline synthesis, verify-before-dedup gating, and mutation verification."""
        databases = self.discover_databases(max_databases=max_databases)
        pipeline = None
        if mode in ("neural", "hybrid") and model_path:
            try:
                from ask_the_database.inference.pipeline import NL2SQLPipeline

                loaded = NL2SQLPipeline(model_path=model_path, max_turns=5)
                if loaded.is_model_loaded:
                    pipeline = loaded
                    logger.info("Loaded protocol-aligned Challenger/Solver from %s", model_path)
            except Exception as exc:
                logger.warning(
                    "Could not load neural Challenger (%s): %s. Using catalog mode.",
                    model_path,
                    exc,
                )

        raw_candidates: list[dict[str, Any]] = []
        db_tables_cache: dict[str, dict[str, TableMetadata]] = {}

        logger.info(
            "Discovered %d unique enterprise databases under %s (excluding tests/solution gold fixtures).",
            len(databases),
            self.databases_dir,
        )

        for idx, (db_id, db_path) in enumerate(databases, start=1):
            db_t0 = time.monotonic()
            try:
                tables = self.sampler.inspect_database(db_path)
                db_tables_cache[db_id] = tables
            except Exception as exc:
                logger.warning(
                    "[%d/%d] Failed to inspect database %s: %s", idx, len(databases), db_path, exc
                )
                continue

            before_n = len(raw_candidates)
            if mode in ("neural", "hybrid") and pipeline is not None:
                raw_candidates.extend(
                    self._generate_neural_candidates(
                        db_id=db_id,
                        db_path=db_path,
                        tables=tables,
                        pipeline=pipeline,
                        num_proposals=neural_proposals_per_db,
                    )
                )
            if mode in ("catalog", "hybrid"):
                raw_candidates.extend(
                    self._generate_catalog_candidates(
                        db_id=db_id,
                        db_path=db_path,
                        tables=tables,
                        max_candidates_per_db=max_candidates_per_db,
                    )
                )
            logger.info(
                "[%d/%d] %s (%d tables) -> +%d raw candidates (%.1fs)",
                idx,
                len(databases),
                db_id,
                len(tables),
                len(raw_candidates) - before_n,
                time.monotonic() - db_t0,
            )

        # Stage 1 & 2 (Verify-Before-Deduplicate):
        # Prioritize neural candidates first (higher structural diversity), then catalog backups.
        # Only count a template slot *after* SQLite execution & mutation verification succeeds so
        # failed/empty queries never evict valid backup candidates sharing the same template.
        ordered_candidates = sorted(
            raw_candidates,
            key=lambda c: 0 if c.get("origin") == "neural" else 1,
        )

        admitted_tasks: list[dict[str, Any]] = []
        rejected_counts: Counter[str] = Counter()
        admitted_db_template_counts: Counter[tuple[str, str]] = Counter()
        admitted_global_template_counts: Counter[str] = Counter()
        admitted_per_db_counts: Counter[str] = Counter()
        ddl_within_budget = 0
        parse_valid_count = 0

        for cand in ordered_candidates:
            db_id = str(cand["db_id"])
            sql_text = str(cand["gold_sql"])
            analysis = self.masker.analyze(sql_text)
            if not analysis.is_read_only_select:
                rejected_counts["not_read_only_select"] += 1
                continue
            parse_valid_count += 1

            tmpl = analysis.masked_template
            pair_key = (db_id, tmpl)
            if admitted_db_template_counts[pair_key] >= max_per_template:
                rejected_counts["duplicate_db_template"] += 1
                continue

            # Enforce global template cap to guarantee corpus-wide syntactic diversity,
            # while allowing any DB with 0 admitted tasks so far to preserve DB coverage.
            if (
                max_per_global_template is not None
                and admitted_global_template_counts[tmpl] >= max_per_global_template
                and admitted_per_db_counts[db_id] > 0
            ):
                rejected_counts["duplicate_global_template"] += 1
                continue

            if self.difficulty_gate.has_sql_leakage(cand["question"], sql_text):
                rejected_counts["sql_leakage"] += 1
                continue

            # Compute compact Gold-Subgraph DDL token estimate (~4 chars/token) before SQLite slice work
            db_tables = db_tables_cache.get(db_id, {})
            gold_ddl = self.sampler.format_subgraph_ddl(db_tables, analysis.gold_tables)
            ddl_tokens_est = max(1, len(gold_ddl) // 4) if gold_ddl else 0
            if ddl_tokens_est > self.max_ddl_tokens:
                rejected_counts["ddl_budget_exceeded"] += 1
                continue

            mut_report = self.mutation_verifier.verify_gold_query(
                db_path=cand["db_path"],
                gold_sql=sql_text,
                gold_tables=analysis.gold_tables,
            )
            if not mut_report.verified:
                rejected_counts[mut_report.reason or "mutation_failed"] += 1
                continue

            # Optional neural solver difficulty gating d(k)
            enriched_for_solver = {**cand, "gold_tables": analysis.gold_tables}
            if run_solver_difficulty_gate and pipeline is not None:
                k_matches, d_reward, bucket, diff_ok = self._score_solver_difficulty(
                    enriched_for_solver,
                    pipeline=pipeline,
                    num_rollouts=self.difficulty_gate.num_rollouts,
                )
                if not diff_ok:
                    rejected_counts[f"difficulty:{bucket}"] += 1
                    continue
            else:
                k_matches, d_reward, bucket = 1, 1.0, "hard_yet_solvable"

            ddl_within_budget += 1
            admitted_db_template_counts[pair_key] += 1
            admitted_global_template_counts[tmpl] += 1
            admitted_per_db_counts[db_id] += 1

            admitted_tasks.append(
                {
                    "db_id": db_id,
                    "db_path": cand["db_path"],
                    "question": cand["question"],
                    "gold_sql": sql_text,
                    "gold_tables": analysis.gold_tables,
                    "masked_template": tmpl,
                    "is_complex_enterprise": bool(analysis.is_complex_enterprise),
                    "complexity_tier": cand.get("complexity_tier", "enterprise"),
                    "origin": cand.get("origin", "catalog"),
                    "gold_ddl_tokens_est": ddl_tokens_est,
                    "difficulty_matches_k": k_matches,
                    "difficulty_reward": d_reward,
                    "difficulty_bucket": bucket,
                    "mutation_verified": True,
                    "source": "sql_zero_enterprise_synthesizer",
                }
            )

        # Compute SQL-Zero batch repetition penalties & Challenger rewards over verified admitted corpus
        batch_penalties = self.masker.compute_batch_repetition_penalties(
            [str(t["gold_sql"]) for t in admitted_tasks]
        )
        for task, rep_penalty in zip(admitted_tasks, batch_penalties, strict=True):
            breakdown = self.difficulty_gate.score_challenger_candidate(
                question=task["question"],
                gold_sql=task["gold_sql"],
                num_matches=int(task["difficulty_matches_k"]),
                repetition_penalty=rep_penalty,
                executes_valid=True,
                non_empty_result=True,
            )
            task["repetition_penalty"] = round(rep_penalty, 4)
            task["challenger_reward"] = breakdown.total_reward

        # Deterministic shuffle across all enterprise databases
        random.Random(self.seed).shuffle(admitted_tasks)

        out_path = Path(output_jsonl)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for item in admitted_tasks:
                f.write(json.dumps(item) + "\n")

        admitted_n = len(admitted_tasks)
        unique_dbs = len({t["db_id"] for t in admitted_tasks})
        unique_templates = len({t["masked_template"] for t in admitted_tasks})
        complex_n = sum(1 for t in admitted_tasks if t["is_complex_enterprise"])
        neural_admitted = sum(1 for t in admitted_tasks if t.get("origin") == "neural")
        catalog_admitted = admitted_n - neural_admitted

        dedup_telemetry = {
            "total_candidates": len(raw_candidates),
            "parse_valid_candidates": parse_valid_count,
            "admitted_count": admitted_n,
            "unique_templates": unique_templates,
            "template_uniqueness_ratio": (
                round(unique_templates / admitted_n, 4) if admitted_n > 0 else 0.0
            ),
            "complex_query_count": complex_n,
            "complex_query_ratio": (round(complex_n / admitted_n, 4) if admitted_n > 0 else 0.0),
        }

        summary: dict[str, Any] = {
            "databases_dir": str(self.databases_dir),
            "databases_discovered": len(databases),
            "databases_covered": unique_dbs,
            "mode": mode,
            "neural_model_loaded": pipeline is not None,
            "raw_candidates_generated": len(raw_candidates),
            "post_dedup_candidates": admitted_n,
            "admitted_tasks": admitted_n,
            "neural_admitted": neural_admitted,
            "catalog_admitted": catalog_admitted,
            "unique_templates": unique_templates,
            "template_uniqueness_ratio": (
                round(unique_templates / admitted_n, 4) if admitted_n > 0 else 0.0
            ),
            "complex_query_count": complex_n,
            "complex_query_ratio": (round(complex_n / admitted_n, 4) if admitted_n > 0 else 0.0),
            "ddl_within_budget_ratio": (
                round(ddl_within_budget / admitted_n, 4) if admitted_n > 0 else 0.0
            ),
            "max_ddl_tokens": self.max_ddl_tokens,
            "max_per_template": max_per_template,
            "max_per_global_template": max_per_global_template,
            "dedup_telemetry": dedup_telemetry,
            "rejected_counts": dict(rejected_counts),
            "output_jsonl": str(out_path),
        }

        summary_path = Path(summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        logger.info(
            "Enterprise synthesis complete: %d admitted tasks (neural=%d, catalog=%d) across %d/%d DBs "
            "(uniqueness=%.2f%%, complex=%.2f%%, DDL<=%d=%.2f%%)",
            admitted_n,
            neural_admitted,
            catalog_admitted,
            unique_dbs,
            len(databases),
            summary["template_uniqueness_ratio"] * 100.0,
            summary["complex_query_ratio"] * 100.0,
            self.max_ddl_tokens,
            summary["ddl_within_budget_ratio"] * 100.0,
        )
        return summary
