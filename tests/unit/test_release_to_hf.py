"""Unit tests for Hugging Face card generator script."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.release_to_hf import (
    cli_generate_cards,
    generate_dataset_card,
    generate_model_card,
)


def test_generate_dataset_card() -> None:
    card = generate_dataset_card("test-user/test-dataset")
    assert "test-user/test-dataset" in card
    assert "reviewed_trajectories" in card
    assert "filtered_rollouts" in card
    assert "spider" in card
    assert "K_SQL" in card


def test_generate_model_card() -> None:
    card = generate_model_card(
        model_repo="test-user/test-model",
        model_variant="harness_zero",
        dataset_repo="test-user/test-dataset",
        release_tag="v1.0.0",
    )
    assert "test-user/test-model" in card
    assert "harness_zero" in card
    assert "v1.0.0" in card
    assert "MVE ADJUDICATION DECISION: GO" in card
    assert "text-to-sql" in card
    assert "\\schema" in card
    assert "0.1268 s (126.80 ms)" in card
    assert "Spearman ρ = 1.0000" in card
    assert "10 → 0 misses" in card
    assert "< 2.0 s" in card


def test_cli_generate_cards(tmp_path: Path) -> None:
    args = argparse.Namespace(
        output_dir=str(tmp_path),
        card_type="all",
        summary_json="",
        dataset_repo="test-user/test-dataset",
        model_repo="test-user/test-model",
        model_variant="harness_zero",
        base_model="Qwen/Qwen2.5-Coder-7B-Instruct",
        release_tag="v1.0.0",
    )
    cli_generate_cards(args)

    dataset_card_path = tmp_path / "DATASET_README.md"
    model_card_path = tmp_path / "MODEL_README.md"

    assert dataset_card_path.is_file()
    assert model_card_path.is_file()
    assert "test-user/test-dataset" in dataset_card_path.read_text(encoding="utf-8")
    assert "test-user/test-model" in model_card_path.read_text(encoding="utf-8")


def test_run_deployment_pipeline_checkpoint_filtering(tmp_path: Path, monkeypatch) -> None:
    from unittest.mock import MagicMock

    from scripts.release_to_hf import run_deployment_pipeline

    monkeypatch.setenv("HF_TOKEN", "dummy_token")
    mock_hf_api = MagicMock()
    monkeypatch.setattr("huggingface_hub.HfApi", lambda **kw: mock_hf_api)

    weights_dir = tmp_path / "models"
    weights_dir.mkdir()

    # Default: checkpoint-* is ignored
    args_default = argparse.Namespace(
        dataset_repo="test-user/test-dataset",
        model_repo="test-user/test-model",
        model_variant="harness_zero",
        base_model="Qwen/Qwen2.5-Coder-7B-Instruct",
        release_tag="",
        summary_json="",
        weights_dir=str(weights_dir),
        dataset_dir=None,
        include_checkpoints=False,
    )
    run_deployment_pipeline(args_default)

    assert mock_hf_api.upload_folder.call_count == 1
    _, kwargs = mock_hf_api.upload_folder.call_args
    assert "checkpoint-*" in kwargs["ignore_patterns"]

    # When include_checkpoints=True: checkpoint-* is NOT ignored
    mock_hf_api.reset_mock()
    args_with_checkpoints = argparse.Namespace(
        dataset_repo="test-user/test-dataset",
        model_repo="test-user/test-model",
        model_variant="harness_zero",
        base_model="Qwen/Qwen2.5-Coder-7B-Instruct",
        release_tag="",
        summary_json="",
        weights_dir=str(weights_dir),
        dataset_dir=None,
        include_checkpoints=True,
    )
    run_deployment_pipeline(args_with_checkpoints)

    assert mock_hf_api.upload_folder.call_count == 1
    _, kwargs_included = mock_hf_api.upload_folder.call_args
    assert "checkpoint-*" not in kwargs_included["ignore_patterns"]


def test_generate_enterprise_grpd_model_and_dataset_cards(tmp_path: Path) -> None:
    """Verify enterprise_grpd model card & enterprise_synthesized dataset card telemetry."""
    import json

    sp1_path = tmp_path / "eval_spider1_enterprise_grpd.json"
    sp1_path.write_text(
        json.dumps(
            {
                "spider": {
                    "total_samples": 1034,
                    "test_suite_accuracy_ts": 70.02,
                    "execution_accuracy_ex": 73.69,
                    "valid_execution_rate_va": 95.55,
                    "recovery_rate_mrr": 1.1,
                }
            }
        ),
        encoding="utf-8",
    )
    sp2_path = tmp_path / "eval_spider2_enterprise_grpd.json"
    sp2_path.write_text(
        json.dumps(
            {
                "spider2_sqlite": {
                    "total_samples": 135,
                    "test_suite_accuracy_ts": 2.96,
                    "execution_accuracy_ex": 2.96,
                    "valid_execution_rate_va": 68.89,
                    "recovery_rate_mrr": 0.0,
                }
            }
        ),
        encoding="utf-8",
    )
    synth_path = tmp_path / "enterprise_synthesis_summary.json"
    synth_path.write_text(
        json.dumps(
            {
                "databases_discovered": 49,
                "databases_covered": 47,
                "admitted_tasks": 605,
                "neural_admitted": 553,
                "catalog_admitted": 52,
                "unique_templates": 519,
                "template_uniqueness_ratio": 0.8579,
                "complex_query_count": 543,
                "complex_query_ratio": 0.8975,
                "ddl_within_budget_ratio": 1.0,
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "cards"
    args = argparse.Namespace(
        output_dir=str(out_dir),
        card_type="all",
        summary_json=str(sp1_path),
        spider2_summary_json=str(sp2_path),
        synthesis_summary_json=str(synth_path),
        dataset_repo="chrisjcc/ask-the-database",
        model_repo="chrisjcc/ask-the-database",
        model_variant="enterprise_grpd",
        base_model="Qwen/Qwen2.5-Coder-7B-Instruct",
        release_tag="v2.0.0",
    )
    cli_generate_cards(args)

    model_card = (out_dir / "MODEL_README.md").read_text(encoding="utf-8")
    assert "enterprise_grpd" in model_card
    assert "70.02%" in model_card
    assert "73.69%" in model_card
    assert "95.55%" in model_card
    assert "68.89%" in model_card
    assert "98.37%" in model_card
    assert "NL2SQLPipeline" in model_card
    assert "PeftModel" in model_card

    dataset_card = (out_dir / "DATASET_README.md").read_text(encoding="utf-8")
    assert "enterprise_synthesized" in dataset_card
    assert "spider2_sqlite.jsonl" in dataset_card
    assert "reviewed_trajectories/train-*" not in dataset_card
    assert "filtered_rollouts/train-*" not in dataset_card
    assert "605" in dataset_card
    assert "553" in dataset_card
    assert "47 / 49" in dataset_card
    assert "85.79%" in dataset_card
    assert "89.75%" in dataset_card
    assert "100.0%" in dataset_card
