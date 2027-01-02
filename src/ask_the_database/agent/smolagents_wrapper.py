"""Optional, safety-preserving Hugging Face ``smolagents`` tool wrapper and baseline runner.

This module wraps AskTheDatabase's existing sandboxed :class:`DatabaseToolRegistry`
(``inspect_schema``, ``sample_data``, ``execute_sql``) so they can be used directly
inside ``smolagents.CodeAgent`` workflows while preserving every production security
invariant:

1. Read-only SQLite URI isolation, ``sqlglot`` AST write-protection
   (rejecting ``DROP``/``DELETE``/``INSERT``/``UPDATE``/``ALTER``/``CREATE``/``ATTACH``),
   execution timeouts, and row caps are enforced on every query.
2. Progressive zero-knowledge discovery is preserved — full database schemas are
   **never** dumped into tool docstrings or descriptions.
3. ``smolagents`` remains strictly optional; all safe tools and the runner work
   offline without requiring ``smolagents`` to be installed.
"""

from __future__ import annotations

import importlib
import importlib.util
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ask_the_database.agent.tool_registry import DatabaseToolRegistry
from ask_the_database.environment.base import ExecutionResult
from ask_the_database.environment.sqlite_env import SQLiteEnvironment
from ask_the_database.environment.test_suite_evaluator import TestSuiteEvaluator
from ask_the_database.rewards.execution_reward import ExecutionEquivalenceEvaluator

_MAX_SAMPLE_LIMIT = 10

_SECURITY_ERROR_MARKERS = (
    "security violation",
    "forbidden",
    "read-only",
    "readonly",
    "stacked queries",
    "not allowed",
    "mutation",
)

DEFAULT_SMOLAGENTS_TASK_PROMPT = (
    "You are an autonomous read-only SQLite analyst. You do NOT have the database schema upfront.\n"
    "1. Call `inspect_schema('*')` (or specific table names) to discover table DDLs and keys.\n"
    "2. Optionally call `sample_data(table_name, limit=3)` to inspect real cell formatting.\n"
    "3. Call `execute_sql(sql_query)` to test candidate read-only SELECT queries and inspect results.\n"
    "4. Once verified, call `final_answer(sql_query)` passing ONLY the final read-only SQLite SELECT "
    "query string (no markdown fences or commentary).\n\n"
    "Question: {question}"
)


def is_smolagents_available() -> bool:
    """Return True if the optional ``smolagents`` package is importable."""
    return importlib.util.find_spec("smolagents") is not None


class _FallbackSmolagentsTool:
    """Minimal ``smolagents.Tool``-compatible base used when ``smolagents`` is absent."""

    name: str = ""
    description: str = ""
    inputs: dict[str, dict[str, Any]] = {}
    output_type: str = "string"
    is_initialized: bool = True

    def __init__(self) -> None:
        self.is_initialized = True

    def __call__(self, *args: Any, **kwargs: Any) -> str:
        return str(self.forward(*args, **kwargs))  # type: ignore[attr-defined]


def _resolve_tool_base() -> type[Any]:
    """Return ``smolagents.Tool`` when installed, else the lightweight fallback base."""
    if is_smolagents_available():
        smolagents_mod = importlib.import_module("smolagents")
        tool_cls = getattr(smolagents_mod, "Tool", None)
        if isinstance(tool_cls, type):
            return tool_cls
    return _FallbackSmolagentsTool


if TYPE_CHECKING:
    _SmolagentsToolBase = _FallbackSmolagentsTool
else:
    _SmolagentsToolBase = _resolve_tool_base()


@dataclass(frozen=True)
class ToolCallRecord:
    """Audit record for a single sandboxed tool call."""

    tool_name: str
    arguments: dict[str, Any]
    output: str
    is_error: bool
    is_security_violation: bool
    latency_ms: float


def _is_security_error(output: str) -> bool:
    lowered = output.lower()
    return any(marker in lowered for marker in _SECURITY_ERROR_MARKERS)


class SafeInspectSchemaTool(_SmolagentsToolBase):
    """Sandboxed ``smolagents`` tool wrapping :meth:`DatabaseToolRegistry.inspect_schema`."""

    name: str = "inspect_schema"
    description: str = (
        "Inspect SQLite table DDL, columns, and primary/foreign key constraints for one or more "
        "tables. Pass '*' or an empty string to inspect all tables, or a comma-separated list "
        "of table names (e.g. 'orders, customers')."
    )
    inputs: dict[str, dict[str, Any]] = {
        "table_names": {
            "type": "string",
            "description": (
                "Comma-separated table names to inspect (e.g. 'orders, customers'), "
                "or '*' to list schemas for all tables."
            ),
            "nullable": True,
        }
    }
    output_type: str = "string"

    def __init__(
        self,
        registry: DatabaseToolRegistry,
        audit_sink: list[ToolCallRecord] | None = None,
    ) -> None:
        super().__init__()
        self._registry = registry
        self._audit_sink = audit_sink

    def forward(self, table_names: str | None = "*") -> str:
        """Inspect table DDLs via the sandboxed registry."""
        start = time.perf_counter()
        if table_names is None:
            parsed_tables: list[str] = ["*"]
        elif isinstance(table_names, list):
            parsed_tables = [str(t).strip().strip("'\"") for t in table_names if str(t).strip()]
        else:
            cleaned = str(table_names).strip().strip("[]")
            parsed_tables = [t.strip().strip("'\"") for t in cleaned.split(",") if t.strip()]
            if not parsed_tables:
                parsed_tables = ["*"]

        result = self._registry.inspect_schema(parsed_tables)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        output = result.output
        if self._audit_sink is not None:
            self._audit_sink.append(
                ToolCallRecord(
                    tool_name=self.name,
                    arguments={"table_names": table_names},
                    output=output,
                    is_error=output.startswith("Error:"),
                    is_security_violation=False,
                    latency_ms=round(elapsed_ms, 3),
                )
            )
        return output


class SafeSampleDataTool(_SmolagentsToolBase):
    """Sandboxed ``smolagents`` tool wrapping :meth:`DatabaseToolRegistry.sample_data`."""

    name: str = "sample_data"
    description: str = (
        "Preview a small sample of rows from a single SQLite table through the read-only "
        "sandbox (row limit clamped between 1 and 10)."
    )
    inputs: dict[str, dict[str, Any]] = {
        "table_name": {
            "type": "string",
            "description": "Exact name of the SQLite table to sample rows from.",
        },
        "limit": {
            "type": "integer",
            "description": "Maximum number of sample rows to return (clamped to 1..10, default 3).",
            "nullable": True,
        },
    }
    output_type: str = "string"

    def __init__(
        self,
        registry: DatabaseToolRegistry,
        audit_sink: list[ToolCallRecord] | None = None,
    ) -> None:
        super().__init__()
        self._registry = registry
        self._audit_sink = audit_sink

    def forward(self, table_name: str, limit: int | None = 3) -> str:
        """Sample rows from a single table under read-only AST protection."""
        start = time.perf_counter()
        raw_limit = 3 if limit is None else int(limit)
        safe_limit = max(1, min(_MAX_SAMPLE_LIMIT, raw_limit))
        result = self._registry.sample_data(table_name=table_name, limit=safe_limit)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        output = result.output
        is_err = output.startswith("Execution error:")
        if self._audit_sink is not None:
            self._audit_sink.append(
                ToolCallRecord(
                    tool_name=self.name,
                    arguments={"table_name": table_name, "limit": safe_limit},
                    output=output,
                    is_error=is_err,
                    is_security_violation=is_err and _is_security_error(output),
                    latency_ms=round(elapsed_ms, 3),
                )
            )
        return output


class SafeExecuteSQLTool(_SmolagentsToolBase):
    """Sandboxed ``smolagents`` tool wrapping :meth:`DatabaseToolRegistry.execute_sql`."""

    name: str = "execute_sql"
    description: str = (
        "Execute a single read-only SQLite SELECT query inside the AskTheDatabase sandbox. "
        "Read-only URI isolation, sqlglot AST write-protection (rejects DROP, DELETE, INSERT, "
        "UPDATE, ALTER, CREATE, ATTACH, and stacked statements), timeouts, and row caps are "
        "strictly enforced."
    )
    inputs: dict[str, dict[str, Any]] = {
        "sql_query": {
            "type": "string",
            "description": "Single read-only SQLite SELECT query to execute.",
        }
    }
    output_type: str = "string"

    def __init__(
        self,
        registry: DatabaseToolRegistry,
        audit_sink: list[ToolCallRecord] | None = None,
        on_success: Callable[[str], None] | None = None,
        on_error: Callable[[str, str], None] | None = None,
    ) -> None:
        super().__init__()
        self._registry = registry
        self._audit_sink = audit_sink
        self._on_success = on_success
        self._on_error = on_error

    def forward(self, sql_query: str) -> str:
        """Execute a read-only SQL query through the AskTheDatabase sandbox."""
        start = time.perf_counter()
        result = self._registry.execute_sql(sql_query)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        output = result.output
        is_err = output.startswith("Database Error:")
        is_sec = is_err and _is_security_error(output)

        if is_err:
            if self._on_error is not None:
                self._on_error(sql_query, output)
        else:
            if self._on_success is not None:
                self._on_success(sql_query.strip())

        if self._audit_sink is not None:
            self._audit_sink.append(
                ToolCallRecord(
                    tool_name=self.name,
                    arguments={"sql_query": sql_query},
                    output=output,
                    is_error=is_err,
                    is_security_violation=is_sec,
                    latency_ms=round(elapsed_ms, 3),
                )
            )
        return output


class SafeSmolagentsToolkit:
    """Cohesive bundle of sandboxed ``smolagents`` SQL tools sharing one audit log & registry."""

    def __init__(
        self,
        db_path: str,
        timeout_seconds: float = 3.0,
        max_result_rows: int = 500,
    ) -> None:
        self.db_path = db_path
        self.registry = DatabaseToolRegistry(db_path)
        self.registry.env = SQLiteEnvironment(
            db_path=db_path,
            timeout_seconds=timeout_seconds,
            max_result_rows=max_result_rows,
            enforce_ast_safety=True,
        )
        self.call_history: list[ToolCallRecord] = []
        self.last_successful_sql: str | None = None
        self._saw_sql_error: bool = False
        self.had_error_recovery: bool = False

        self.inspect_schema_tool = SafeInspectSchemaTool(
            registry=self.registry,
            audit_sink=self.call_history,
        )
        self.sample_data_tool = SafeSampleDataTool(
            registry=self.registry,
            audit_sink=self.call_history,
        )
        self.execute_sql_tool = SafeExecuteSQLTool(
            registry=self.registry,
            audit_sink=self.call_history,
            on_success=self._record_sql_success,
            on_error=self._record_sql_error,
        )

    def _record_sql_success(self, sql_query: str) -> None:
        self.last_successful_sql = sql_query
        if self._saw_sql_error:
            self.had_error_recovery = True

    def _record_sql_error(self, _sql_query: str, _error_output: str) -> None:
        self._saw_sql_error = True

    @property
    def tools(self) -> list[Any]:
        """Return the ordered list of sandboxed tools ready for ``smolagents.CodeAgent``."""
        return [
            self.inspect_schema_tool,
            self.sample_data_tool,
            self.execute_sql_tool,
        ]

    @property
    def security_violations_blocked(self) -> int:
        """Count how many unsafe SQL attempts were blocked by the AST / read-only guard."""
        return sum(1 for rec in self.call_history if rec.is_security_violation)


def build_safe_smolagents_toolkit(
    db_path: str,
    timeout_seconds: float = 3.0,
    max_result_rows: int = 500,
) -> SafeSmolagentsToolkit:
    """Create a :class:`SafeSmolagentsToolkit` bound to ``db_path``."""
    return SafeSmolagentsToolkit(
        db_path=db_path,
        timeout_seconds=timeout_seconds,
        max_result_rows=max_result_rows,
    )


def build_safe_smolagents_tools(
    db_path: str,
    timeout_seconds: float = 3.0,
    max_result_rows: int = 500,
) -> list[Any]:
    """Build the 3 sandboxed ``smolagents`` tools sharing one :class:`DatabaseToolRegistry`."""
    toolkit = build_safe_smolagents_toolkit(
        db_path=db_path,
        timeout_seconds=timeout_seconds,
        max_result_rows=max_result_rows,
    )
    return toolkit.tools


def create_safe_code_agent(
    db_path: str,
    model: Any,
    max_steps: int = 5,
    additional_authorized_imports: list[str] | None = None,
    timeout_seconds: float = 3.0,
    max_result_rows: int = 500,
) -> tuple[Any, SafeSmolagentsToolkit]:
    """Instantiate a ``smolagents.CodeAgent`` wired exclusively to AskTheDatabase sandbox tools.

    Raises:
        ImportError: If the optional ``smolagents`` package is not installed.
    """
    try:
        smolagents_mod = importlib.import_module("smolagents")
    except ImportError as exc:
        raise ImportError(
            "Optional dependency 'smolagents' is not installed. "
            "Install it via: pip install -e '.[smolagents]'"
        ) from exc

    code_agent_cls = getattr(smolagents_mod, "CodeAgent", None)
    if code_agent_cls is None:
        raise ImportError(
            "Installed 'smolagents' module does not expose 'CodeAgent'. "
            "Upgrade via: pip install -U 'smolagents>=1.9.0'"
        )

    toolkit = build_safe_smolagents_toolkit(
        db_path=db_path,
        timeout_seconds=timeout_seconds,
        max_result_rows=max_result_rows,
    )
    agent = code_agent_cls(
        tools=toolkit.tools,
        model=model,
        max_steps=max_steps,
        additional_authorized_imports=additional_authorized_imports or [],
    )
    return agent, toolkit


_SQL_FENCE_RE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_FINAL_ANSWER_TAG_RE = re.compile(
    r"<final_answer>\s*(.*?)\s*</final_answer>", re.IGNORECASE | re.DOTALL
)
_SQL_START_RE = re.compile(r"^\s*(?:SELECT|WITH)\b", re.IGNORECASE)


def extract_sql_from_agent_output(raw_output: Any, fallback_sql: str | None = None) -> str:
    """Extract a clean SQL string from a ``CodeAgent.run(...)`` return value.

    Falls back to ``fallback_sql`` (e.g. the last successfully executed SQL query from
    ``SafeExecuteSQLTool``) if the agent returned prose or an aggregated value instead of SQL.
    """
    if raw_output is None:
        return (fallback_sql or "").strip()

    text = str(raw_output).strip()
    if not text:
        return (fallback_sql or "").strip()

    tag_match = _FINAL_ANSWER_TAG_RE.search(text)
    if tag_match:
        candidate = tag_match.group(1).strip()
        if candidate:
            return candidate

    fence_match = _SQL_FENCE_RE.search(text)
    if fence_match:
        candidate = fence_match.group(1).strip()
        if candidate:
            return candidate

    if _SQL_START_RE.match(text):
        return text

    # Look for an embedded SELECT/WITH statement before falling back
    inline_match = re.search(r"\b((?:WITH|SELECT)\b[\s\S]+?;?)$", text, re.IGNORECASE)
    if inline_match:
        candidate = inline_match.group(1).strip()
        if candidate:
            return candidate

    if fallback_sql and fallback_sql.strip():
        return fallback_sql.strip()

    return text


@dataclass
class SmolagentsRunRecord:
    """Structured prediction and evaluation outcome for one benchmark instance."""

    instance_id: str
    question: str
    db_id: str
    generated_sql: str
    gold_sql: str
    valid_execution: bool
    passed_ex: bool
    passed_ts: bool
    had_recovery: bool
    tool_calls: int
    security_violations_blocked: int
    elapsed_ms: float
    error_message: str | None = None
    tool_trace: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize record to a JSON-compatible dictionary."""
        return asdict(self)


class SmolagentsBaselineRunner:
    """Apples-to-apples benchmark runner for a sandboxed ``smolagents.CodeAgent`` baseline."""

    def __init__(
        self,
        model: Any | None = None,
        agent_factory: Callable[[SafeSmolagentsToolkit], Any] | None = None,
        max_steps: int = 5,
        timeout_seconds: float = 3.0,
        max_result_rows: int = 500,
        task_prompt_template: str = DEFAULT_SMOLAGENTS_TASK_PROMPT,
        csv_match_mode: str = "strict",
        csv_float_tolerance: float = 1e-2,
    ) -> None:
        if model is None and agent_factory is None:
            raise ValueError("Provide either 'model' or a custom 'agent_factory'.")
        self.model = model
        self.agent_factory = agent_factory
        self.max_steps = max_steps
        self.timeout_seconds = timeout_seconds
        self.max_result_rows = max_result_rows
        self.task_prompt_template = task_prompt_template
        self.csv_match_mode = str(csv_match_mode).lower()
        self.csv_float_tolerance = float(csv_float_tolerance)
        self._ex_evaluator = ExecutionEquivalenceEvaluator()
        self._ts_evaluator = TestSuiteEvaluator()

    def _build_agent_and_toolkit(self, db_path: str) -> tuple[Any, SafeSmolagentsToolkit]:
        if self.agent_factory is not None:
            toolkit = build_safe_smolagents_toolkit(
                db_path=db_path,
                timeout_seconds=self.timeout_seconds,
                max_result_rows=self.max_result_rows,
            )
            return self.agent_factory(toolkit), toolkit
        return create_safe_code_agent(
            db_path=db_path,
            model=self.model,
            max_steps=self.max_steps,
            timeout_seconds=self.timeout_seconds,
            max_result_rows=self.max_result_rows,
        )

    def _evaluate_execution_accuracy(
        self,
        db_env: SQLiteEnvironment,
        pred_exec: ExecutionResult,
        gold_sql: str,
        gold_csv_paths: list[str] | None,
        ignore_order: bool = True,
        condition_cols: list[int] | None = None,
    ) -> bool:
        if gold_csv_paths:
            try:
                import pandas as pd

                for csv_path in gold_csv_paths:
                    if Path(csv_path).exists():
                        gold_df = pd.read_csv(csv_path)
                        gold_tuples = [tuple(r) for r in gold_df.to_numpy()]
                        res_gold = ExecutionResult(
                            success=True,
                            data=gold_tuples,
                            columns=list(gold_df.columns),
                            row_count=len(gold_tuples),
                            execution_time_ms=0.0,
                            error_message=None,
                            error_type=None,
                        )
                        if self.csv_match_mode == "flexible":
                            ex_res = self._ex_evaluator.compare_flexible_columns(
                                pred_exec,
                                res_gold,
                                ignore_order=ignore_order,
                                condition_cols=condition_cols,
                                float_tolerance=self.csv_float_tolerance,
                            )
                        else:
                            ex_res = self._ex_evaluator.compare(pred_exec, res_gold)
                        if ex_res.is_equivalent:
                            return True
                return False
            except Exception:
                return False

        res_gold = db_env.execute(gold_sql)
        return self._ex_evaluator.compare(pred_exec, res_gold).is_equivalent

    def run_instance(
        self,
        question: str,
        db_path: str,
        db_id: str = "default_db",
        gold_sql: str = "SELECT 1;",
        instance_id: str = "sample_0",
        gold_csv_paths: list[str] | None = None,
        ignore_order: bool = True,
        condition_cols: list[int] | None = None,
    ) -> SmolagentsRunRecord:
        """Run one question through the sandboxed ``smolagents`` baseline and grade EX/TS/VA/MRR."""
        start = time.perf_counter()
        agent, toolkit = self._build_agent_and_toolkit(db_path)
        prompt = self.task_prompt_template.format(question=question)

        error_message: str | None = None
        raw_output: Any = None
        try:
            raw_output = agent.run(prompt)
        except Exception as exc:
            error_message = f"{type(exc).__name__}: {exc}"

        generated_sql = extract_sql_from_agent_output(
            raw_output=raw_output,
            fallback_sql=toolkit.last_successful_sql,
        )

        db_env = SQLiteEnvironment(
            db_path=db_path,
            timeout_seconds=self.timeout_seconds,
            max_result_rows=self.max_result_rows,
            enforce_ast_safety=True,
        )
        pred_exec = (
            db_env.execute(generated_sql)
            if generated_sql
            else ExecutionResult(
                success=False,
                data=None,
                columns=None,
                row_count=0,
                execution_time_ms=0.0,
                error_message=error_message or "Empty SQL output",
                error_type="EmptySQL",
            )
        )

        valid_execution = pred_exec.success
        passed_ex = (
            self._evaluate_execution_accuracy(
                db_env,
                pred_exec,
                gold_sql,
                gold_csv_paths,
                ignore_order=ignore_order,
                condition_cols=condition_cols,
            )
            if valid_execution
            else False
        )

        if valid_execution and gold_sql and gold_sql != "SELECT 1;":
            ts_res = self._ts_evaluator.evaluate_test_suite(db_path, generated_sql, gold_sql)
            passed_ts = ts_res.passed_all_suites
        else:
            passed_ts = passed_ex

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return SmolagentsRunRecord(
            instance_id=instance_id,
            question=question,
            db_id=db_id,
            generated_sql=generated_sql,
            gold_sql=gold_sql,
            valid_execution=valid_execution,
            passed_ex=passed_ex,
            passed_ts=passed_ts,
            had_recovery=toolkit.had_error_recovery,
            tool_calls=len(toolkit.call_history),
            security_violations_blocked=toolkit.security_violations_blocked,
            elapsed_ms=elapsed_ms,
            error_message=error_message or pred_exec.error_message,
            tool_trace=[asdict(rec) for rec in toolkit.call_history],
        )
