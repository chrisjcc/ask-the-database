"""CLI benchmark runner comparing a sandboxed ``smolagents.CodeAgent`` against AskTheDatabase.

Produces the exact same summary JSON schema (``test_suite_accuracy_ts``,
``execution_accuracy_ex``, ``valid_execution_rate_va``, ``recovery_rate_mrr``) and
JSONL prediction traces as ``scripts/evaluate_benchmark.py`` for apples-to-apples
comparison against ``enterprise_grpd`` (70.02% TS / 95.55% VA on Spider 1.0 Dev).
"""

from __future__ import annotations

import ask_the_database  # noqa: F401 - Triggers sanitize_user_site() before any third-party imports

# isort: split

import argparse
import importlib
import json
import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tqdm import tqdm

from ask_the_database.agent.smolagents_wrapper import (
    SafeSmolagentsToolkit,
    SmolagentsBaselineRunner,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


class _DryRunDeterministicAgent:
    """Offline mock agent exercising all sandboxed tools without a live LLM."""

    def __init__(self, toolkit: SafeSmolagentsToolkit) -> None:
        self._toolkit = toolkit

    def run(self, _task_prompt: str) -> str:
        ddl = self._toolkit.inspect_schema_tool("*")
        table_match = re.search(
            r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[`\"\[]?([A-Za-z_][A-Za-z0-9_]*)[`\"\]]?",
            ddl,
            re.IGNORECASE,
        )
        if not table_match:
            return "SELECT 1;"
        table_name = table_match.group(1)
        self._toolkit.sample_data_tool(table_name=table_name, limit=2)
        sql = f"SELECT COUNT(*) FROM {table_name};"
        self._toolkit.execute_sql_tool(sql)
        return sql


def _build_smolagents_model(backend: str, model_id: str) -> Any:
    """Lazily construct a ``smolagents`` model wrapper for the selected backend."""
    try:
        smolagents_mod = importlib.import_module("smolagents")
    except ImportError as exc:
        raise ImportError(
            "Optional dependency 'smolagents' is required for live baseline runs. "
            "Install it via: pip install -e '.[smolagents]' (or pass --dry-run for offline checks)."
        ) from exc

    if backend == "inference_client":
        cls = getattr(smolagents_mod, "InferenceClientModel", None) or getattr(
            smolagents_mod, "HfApiModel", None
        )
        if cls is None:
            raise ImportError(
                "Installed 'smolagents' version does not provide InferenceClientModel or HfApiModel."
            )
        return cls(model_id=model_id)
    if backend == "transformers":
        cls = getattr(smolagents_mod, "TransformersModel", None)
        if cls is None:
            raise ImportError("Installed 'smolagents' version does not provide TransformersModel.")
        return cls(model_id=model_id)
    if backend == "litellm":
        cls = getattr(smolagents_mod, "LiteLLMModel", None)
        if cls is None:
            raise ImportError("Installed 'smolagents' version does not provide LiteLLMModel.")
        return cls(model_id=model_id)
    raise ValueError(f"Unsupported model backend '{backend}'.")


def resolve_benchmark_dataset_path(benchmark: str, explicit_path: str | None = None) -> Path | None:
    """Resolve benchmark JSONL path matching ``scripts/evaluate_benchmark.py`` conventions."""
    if explicit_path:
        path = Path(explicit_path)
        return path if path.exists() else None

    candidate_paths = [
        Path(f"data/processed/{benchmark}_eval.jsonl"),
        Path(f"data/processed/{benchmark}_validation.jsonl"),
        Path(f"data/processed/{benchmark}_val.jsonl"),
        Path(f"data/processed/{benchmark}.jsonl"),
    ]
    if benchmark in ("spider", "spider_dev", "val"):
        candidate_paths.append(Path("data/processed/val.jsonl"))

    for candidate in candidate_paths:
        if candidate.exists():
            return candidate
    return None


def run_smolagents_baseline_evaluation(
    benchmark: str = "spider",
    dataset_path: str | None = None,
    model_id: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
    model_backend: str = "inference_client",
    max_samples: int | None = None,
    max_steps: int = 5,
    csv_match_mode: str = "auto",
    csv_float_tolerance: float = 0.01,
    output_dir: str | Path = "results/smolagents_baseline",
    summary_file: str | Path = "results/eval_smolagents_baseline.json",
    custom_samples: list[dict[str, Any]] | None = None,
    agent_factory: Callable[[SafeSmolagentsToolkit], Any] | None = None,
) -> dict[str, Any]:
    """Execute the sandboxed ``smolagents`` baseline evaluation and persist metrics."""
    samples: list[dict[str, Any]] = []
    if custom_samples is not None:
        samples = list(custom_samples)
    else:
        resolved = resolve_benchmark_dataset_path(benchmark, dataset_path)
        if resolved is None:
            raise FileNotFoundError(
                f"Benchmark dataset for '{benchmark}' not found "
                f"(explicit_path={dataset_path!r}). Run `make preprocess` first."
            )
        with open(resolved, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    samples.append(json.loads(line))

    if max_samples is not None:
        samples = samples[: int(max_samples)]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = Path(summary_file)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    pred_file = out_dir / f"{benchmark}_predictions.jsonl"
    if pred_file.exists():
        pred_file.unlink()

    effective_csv_mode = (
        ("flexible" if benchmark == "spider2_sqlite" else "strict")
        if csv_match_mode == "auto"
        else str(csv_match_mode).lower()
    )

    if agent_factory is not None:
        runner = SmolagentsBaselineRunner(
            agent_factory=agent_factory,
            max_steps=max_steps,
            csv_match_mode=effective_csv_mode,
            csv_float_tolerance=csv_float_tolerance,
        )
    elif model_backend == "dry_run":
        runner = SmolagentsBaselineRunner(
            agent_factory=_DryRunDeterministicAgent,
            max_steps=max_steps,
            csv_match_mode=effective_csv_mode,
            csv_float_tolerance=csv_float_tolerance,
        )
    else:
        model = _build_smolagents_model(backend=model_backend, model_id=model_id)
        runner = SmolagentsBaselineRunner(
            model=model,
            max_steps=max_steps,
            csv_match_mode=effective_csv_mode,
            csv_float_tolerance=csv_float_tolerance,
        )

    total = len(samples)
    ext_knowledge_loaded_count = sum(1 for item in samples if item.get("external_knowledge_loaded"))
    ts_passed, ex_passed, valid_count, recoveries, total_tool_calls, total_sec_blocks = (
        0,
        0,
        0,
        0,
        0,
        0,
    )
    leaderboard: dict[str, Any] = {}

    for idx, sample in enumerate(tqdm(samples, desc=f"smolagents:{benchmark}")):
        gold_csv_paths = sample.get("gold_csv_paths") or (
            [sample["gold_csv_path"]] if sample.get("gold_csv_path") else None
        )
        record = runner.run_instance(
            question=sample["question"],
            db_path=sample["db_path"],
            db_id=sample.get("db_id", "default_db"),
            gold_sql=sample.get("gold_sql", "SELECT 1;"),
            instance_id=str(
                sample.get("instance_id") or sample.get("question_id") or f"sample_{idx}"
            ),
            gold_csv_paths=gold_csv_paths,
            ignore_order=bool(sample.get("ignore_order", True)),
            condition_cols=sample.get("condition_cols"),
        )

        if record.valid_execution:
            valid_count += 1
        if record.passed_ex:
            ex_passed += 1
        if record.passed_ts:
            ts_passed += 1
        if record.had_recovery and record.passed_ts:
            recoveries += 1
        total_tool_calls += record.tool_calls
        total_sec_blocks += record.security_violations_blocked

        with open(pred_file, "a", encoding="utf-8") as pred_handle:
            pred_handle.write(json.dumps(record.to_dict()) + "\n")

        evaluated = idx + 1
        leaderboard[benchmark] = {
            "total_samples": total,
            "samples_evaluated": evaluated,
            "model_id": model_id if model_backend != "dry_run" else "dry_run_deterministic",
            "model_backend": model_backend,
            "max_steps": max_steps,
            "csv_match_mode": effective_csv_mode,
            "external_knowledge_loaded_count": ext_knowledge_loaded_count,
            "test_suite_accuracy_ts": round(ts_passed / evaluated * 100, 2),
            "execution_accuracy_ex": round(ex_passed / evaluated * 100, 2),
            "valid_execution_rate_va": round(valid_count / evaluated * 100, 2),
            "recovery_rate_mrr": round(recoveries / max(1, evaluated - ex_passed) * 100, 2),
            "avg_tool_calls": round(total_tool_calls / evaluated, 2),
            "security_violations_blocked": total_sec_blocks,
        }
        with open(summary_path, "w", encoding="utf-8") as sf:
            json.dump(leaderboard, sf, indent=2)

    leaderboard[benchmark] = {
        "total_samples": total,
        "model_id": model_id if model_backend != "dry_run" else "dry_run_deterministic",
        "model_backend": model_backend,
        "max_steps": max_steps,
        "csv_match_mode": effective_csv_mode,
        "external_knowledge_loaded_count": ext_knowledge_loaded_count,
        "test_suite_accuracy_ts": round(ts_passed / total * 100, 2) if total else 0.0,
        "execution_accuracy_ex": round(ex_passed / total * 100, 2) if total else 0.0,
        "valid_execution_rate_va": round(valid_count / total * 100, 2) if total else 0.0,
        "recovery_rate_mrr": (
            round(recoveries / max(1, total - ex_passed) * 100, 2) if total else 0.0
        ),
        "avg_tool_calls": round(total_tool_calls / total, 2) if total else 0.0,
        "security_violations_blocked": total_sec_blocks,
    }
    with open(summary_path, "w", encoding="utf-8") as sf:
        json.dump(leaderboard, sf, indent=2)

    logger.info("Smolagents baseline evaluation complete. Summary written to %s", summary_path)
    return leaderboard


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Evaluate a sandboxed smolagents.CodeAgent baseline on AskTheDatabase benchmarks."
    )
    parser.add_argument(
        "--benchmark",
        default="spider",
        choices=["spider", "spider2_sqlite", "spider_dk", "spider_syn", "spider_realistic"],
        help="Benchmark split to evaluate.",
    )
    parser.add_argument(
        "--dataset-path",
        default=None,
        help="Optional explicit path to a benchmark JSONL file.",
    )
    parser.add_argument(
        "--model-id",
        default="Qwen/Qwen2.5-Coder-7B-Instruct",
        help="Model identifier passed to the selected smolagents model backend.",
    )
    parser.add_argument(
        "--model-backend",
        default="inference_client",
        choices=["inference_client", "transformers", "litellm", "dry_run"],
        help="smolagents model backend (use 'dry_run' for offline sanity checks).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Shortcut for --model-backend dry_run (zero network/GPU deterministic tool check).",
    )
    parser.add_argument("--max-samples", type=int, default=None, help="Cap evaluated instances.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=5,
        help="Maximum CodeAgent ReAct steps (default 5 to match AskTheDatabase max_turns=5).",
    )
    parser.add_argument(
        "--csv-match-mode",
        default="auto",
        choices=["auto", "strict", "flexible"],
        help="Gold CSV grading mode ('auto' uses 'flexible' for spider2_sqlite, else 'strict').",
    )
    parser.add_argument(
        "--csv-float-tolerance",
        type=float,
        default=0.01,
        help="Absolute numeric tolerance for flexible CSV grading.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/smolagents_baseline",
        help="Directory for per-instance prediction JSONL traces.",
    )
    parser.add_argument(
        "--summary-file",
        default="results/eval_smolagents_baseline.json",
        help="Path for the aggregated JSON summary metrics.",
    )
    return parser


def main() -> None:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args()
    backend = "dry_run" if args.dry_run else args.model_backend
    run_smolagents_baseline_evaluation(
        benchmark=args.benchmark,
        dataset_path=args.dataset_path,
        model_id=args.model_id,
        model_backend=backend,
        max_samples=args.max_samples,
        max_steps=args.max_steps,
        csv_match_mode=args.csv_match_mode,
        csv_float_tolerance=args.csv_float_tolerance,
        output_dir=args.output_dir,
        summary_file=args.summary_file,
    )


if __name__ == "__main__":
    main()
