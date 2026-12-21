"""CLI entrypoint for offline SQL-Zero Enterprise Task Synthesis over Spider 2.0-DBT databases."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ask_the_database.synthesis.enterprise_synthesizer import EnterpriseTaskSynthesizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("synthesize_enterprise_tasks")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for enterprise task synthesis."""
    parser = argparse.ArgumentParser(
        description="Synthesize mutation-verified enterprise Text-to-SQL tasks over Spider 2.0-DBT SQLite DBs."
    )
    parser.add_argument(
        "--databases-dir",
        type=Path,
        default=Path("data/databases/spider2_dbt"),
        help="Directory containing converted Spider 2.0-DBT SQLite databases.",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=Path("data/processed/enterprise_synthesized.jsonl"),
        help="Output JSONL path for admitted enterprise training tasks.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path("results/enterprise_synthesis_summary.json"),
        help="Output JSON path for Gate M1 synthesis telemetry summary.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("catalog", "neural", "hybrid"),
        default="hybrid",
        help="Synthesis mode: 'catalog' (schema-driven), 'neural' (LLM Challenger), or 'hybrid' (both).",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/rlvr/c6_iter_r2_grpd",
        help="Protocol-aligned Challenger/Solver checkpoint path (used in neural/hybrid modes).",
    )
    parser.add_argument(
        "--max-databases",
        type=int,
        default=None,
        help="Optional cap on number of databases to process.",
    )
    parser.add_argument(
        "--max-candidates-per-db",
        type=int,
        default=36,
        help="Maximum catalog candidates generated per database.",
    )
    parser.add_argument(
        "--neural-proposals-per-db",
        type=int,
        default=20,
        help="Maximum neural Challenger proposals generated per database.",
    )
    parser.add_argument(
        "--max-per-template",
        type=int,
        default=1,
        help="Maximum admitted tasks sharing a masked AST template within the same database.",
    )
    parser.add_argument(
        "--max-per-global-template",
        type=int,
        default=4,
        help="Maximum admitted tasks sharing a masked AST template across all databases (0 disables).",
    )
    parser.add_argument(
        "--run-difficulty-gate",
        action="store_true",
        default=False,
        help="Run n=5 neural solver rollouts to filter tasks via SQL-Zero d(k) difficulty gating.",
    )
    parser.add_argument(
        "--max-ddl-tokens",
        type=int,
        default=2500,
        help="Maximum allowed estimated tokens for Gold-Subgraph DDL.",
    )
    parser.add_argument(
        "--max-rows-per-slice",
        type=int,
        default=2000,
        help="Maximum rows copied per gold table into bounded in-memory mutation slices.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed.",
    )
    return parser.parse_args()


def main() -> None:
    """Run offline enterprise task synthesis."""
    args = parse_args()
    synth = EnterpriseTaskSynthesizer(
        databases_dir=args.databases_dir,
        max_ddl_tokens=args.max_ddl_tokens,
        max_rows_per_slice=args.max_rows_per_slice,
        seed=args.seed,
    )
    global_cap = args.max_per_global_template if args.max_per_global_template > 0 else None
    summary = synth.synthesize(
        output_jsonl=args.output_jsonl,
        summary_json=args.summary_json,
        mode=args.mode,
        model_path=args.model_path,
        max_databases=args.max_databases,
        max_candidates_per_db=args.max_candidates_per_db,
        neural_proposals_per_db=args.neural_proposals_per_db,
        run_solver_difficulty_gate=args.run_difficulty_gate,
        max_per_template=args.max_per_template,
        max_per_global_template=global_cap,
    )
    logger.info(
        "Saved synthesis summary to %s (%d tasks admitted).",
        args.summary_json,
        summary["admitted_tasks"],
    )


if __name__ == "__main__":
    main()
