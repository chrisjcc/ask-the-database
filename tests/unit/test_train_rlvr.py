"""Unit tests for Multi-Turn RLVR training entrypoint and pipeline execution."""

from pathlib import Path

import pytest
from omegaconf import OmegaConf

pytest.importorskip(
    "torch",
    reason="PyTorch is required for training and adapter tests. Install via 'make install' or 'pip install -e .[training]'.",
)

from scripts.train_rlvr import run_rlvr_training


def test_rlvr_dry_run_pipeline_execution(tmp_path: Path) -> None:
    """Test run_rlvr_training executes multi-turn rollouts and saves artifacts in dry-run mode."""
    out_dir = tmp_path / "rlvr_output"
    cfg = OmegaConf.create(
        {
            "training": {
                "model_path": "models/sft/final",
                "output_dir": str(out_dir),
                "num_rollouts_per_prompt": 4,
                "max_turns": 4,
                "step_penalty": -0.05,
                "recovery_bonus": 0.3,
                "max_steps": 2,
                "dry_run": True,
            },
            "reward": {
                "float_tolerance": 0.0001,
                "use_test_suite": False,
            },
        }
    )

    telemetry = run_rlvr_training(cfg)

    assert telemetry["status"] == "dry_run_completed"
    assert telemetry["episodes_completed"] == 2
    assert len(telemetry["mean_rewards"]) == 2
    assert len(telemetry["group_advantages"]) == 2

    # Verify persisted state file and adapter artifacts
    state_file = out_dir / "training_state.json"
    assert state_file.exists()
    assert (out_dir / "adapter_config.json").exists()
    assert (out_dir / "adapter_model.safetensors").exists()


def test_rlvr_micro_batch_backward_pass() -> None:
    """Test micro-batched sequence-by-sequence backward pass computes valid non-NaN gradients."""
    from types import SimpleNamespace

    import torch
    import torch.nn as nn

    class TinyLM(nn.Module):
        def __init__(self, vocab_size: int = 32, d_model: int = 16) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab_size, d_model)
            self.head = nn.Linear(d_model, vocab_size)

        def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
            h = self.emb(input_ids)
            logits = self.head(h)
            return SimpleNamespace(logits=logits)

    model = TinyLM()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    num_rollouts = 4
    seq_len = 10
    padded_ids = torch.randint(0, 32, (num_rollouts, seq_len))
    rollout_rewards = [0.0, 1.0, -1.0, 0.5]
    token_active_mask = torch.ones((num_rollouts, seq_len - 1), dtype=torch.float32)
    effective_tokens = float(token_active_mask.sum().item())

    rewards_tensor = torch.tensor(rollout_rewards, dtype=torch.float32)
    means = rewards_tensor.mean()
    stds = rewards_tensor.std(unbiased=False)
    adv_flat = (rewards_tensor - means) / (stds + 1e-8)

    optimizer.zero_grad(set_to_none=True)
    total_policy_loss = 0.0

    for b_i in range(num_rollouts):
        sub_mask = token_active_mask[b_i : b_i + 1]
        sub_ids = padded_ids[b_i : b_i + 1]
        sub_targets = sub_ids[:, 1:]
        sub_out = model(input_ids=sub_ids)
        sub_logits = sub_out.logits[:, :-1, :]

        sub_tok_logps = -torch.nn.functional.cross_entropy(
            sub_logits.reshape(-1, sub_logits.size(-1)),
            sub_targets.reshape(-1),
            reduction="none",
        ).reshape(1, -1)

        sub_adv = adv_flat[b_i]
        ratio = torch.exp(sub_tok_logps - sub_tok_logps.detach())
        eps = 0.2
        surr1 = ratio * sub_adv
        surr2 = torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * sub_adv
        token_loss = -torch.min(surr1, surr2)

        seq_loss = (token_loss * sub_mask).sum() / float(effective_tokens)
        seq_loss.backward()
        total_policy_loss += float(seq_loss.item())

    grad_norm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0
    for p in model.parameters():
        assert p.grad is not None
        assert not torch.isnan(p.grad).any()

    optimizer.step()


def test_grpo_training_config_reads_nested_training_distillation() -> None:
    """Verify GRPOTrainingConfig parses nested training.distillation settings (C5 inverse, C6 privileged)."""
    from ask_the_database.training.adapters.trl_grpo import GRPOTrainingConfig

    cfg_c5 = OmegaConf.create(
        {
            "training": {
                "algorithm": "grpd",
                "distillation": {
                    "enabled": True,
                    "gating_mode": "inverse",
                    "privileged_schema": False,
                    "share_base_model": True,
                },
            }
        }
    )
    parsed_c5 = GRPOTrainingConfig.from_dict_config(cfg_c5)
    assert parsed_c5.distillation_enabled is True
    assert parsed_c5.gating_mode == "inverse"
    assert parsed_c5.privileged_schema is False

    cfg_c6 = OmegaConf.create(
        {
            "training": {
                "algorithm": "grpd",
                "distillation": {
                    "enabled": True,
                    "gating_mode": "relu",
                    "privileged_schema": True,
                    "share_base_model": True,
                    "weight": 0.25,
                    "log_ratio_clip": 2.5,
                },
            }
        }
    )
    parsed_c6 = GRPOTrainingConfig.from_dict_config(cfg_c6)
    assert parsed_c6.distillation_enabled is True
    assert parsed_c6.gating_mode == "relu"
    assert parsed_c6.privileged_schema is True
    assert parsed_c6.distillation_weight == 0.25
    assert parsed_c6.distillation_log_ratio_clip == 2.5


@pytest.mark.parametrize(
    ("algo", "gating_mode", "privileged_schema"),
    [
        ("grpo", "none", False),
        ("opd", "none", False),
        ("opdvr", "relu", False),
        ("grpd", "relu", False),
        ("grpd", "inverse", False),
        ("grpd", "relu", True),
    ],
)
def test_rlvr_live_training_updates_model_weights_for_all_conditions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    algo: str,
    gating_mode: str,
    privileged_schema: bool,
) -> None:
    """Verify non-dry-run run_rlvr_training updates model parameters without swallowed errors for C1-C6."""
    import sqlite3
    from types import SimpleNamespace

    import torch
    import torch.nn as nn

    import scripts.train_rlvr as train_rlvr_mod

    db_path = tmp_path / "mini.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE users (id INT PRIMARY KEY, name TEXT);")
    conn.execute("INSERT INTO users VALUES (1, 'Alice'), (2, 'Bob');")
    conn.close()

    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    (processed_dir / "train.jsonl").write_text(
        '{"question": "List user names", "gold_sql": "SELECT name FROM users;", '
        f'"db_id": "mini", "db_path": "{db_path}"}}\n',
        encoding="utf-8",
    )

    class MiniTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [(abs(hash(tok)) % 60) + 1 for tok in text.split()] or [1]

        def save_pretrained(self, out_dir: Path) -> None:
            (Path(out_dir) / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    class MiniPeftLM(nn.Module):
        """Lightweight causal LM mimicking a loaded PEFT LoRA adapter."""

        def __init__(self, vocab_size: int = 64, d_model: int = 16) -> None:
            super().__init__()
            self.peft_config = {"default": {}}
            self.emb = nn.Embedding(vocab_size, d_model)
            self.base_proj = nn.Linear(d_model, vocab_size)
            self.lora_B = nn.Linear(d_model, vocab_size, bias=False)
            # Start with non-zero LoRA weight (as in loaded SFT checkpoint) and frozen base
            for p in self.emb.parameters():
                p.requires_grad = False
            for p in self.base_proj.parameters():
                p.requires_grad = False
            nn.init.normal_(self.lora_B.weight, std=0.05)
            # Mimic PeftModel.from_pretrained default is_trainable=False so train_rlvr must unfreeze it
            self.lora_B.weight.requires_grad = False
            self._adapter_disabled = False

        def disable_adapter(self):  # type: ignore[no-untyped-def]
            from contextlib import contextmanager

            @contextmanager
            def _ctx():  # type: ignore[no-untyped-def]
                self._adapter_disabled = True
                try:
                    yield
                finally:
                    self._adapter_disabled = False

            return _ctx()

        def forward(
            self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
        ) -> SimpleNamespace:
            h = self.emb(input_ids)
            h_ctx = torch.cumsum(h, dim=1) / torch.arange(
                1, h.shape[1] + 1, device=h.device, dtype=h.dtype
            ).view(1, -1, 1)
            logits = self.base_proj(h_ctx)
            if not self._adapter_disabled:
                logits = logits + self.lora_B(h_ctx)
            return SimpleNamespace(logits=logits)

        def save_pretrained(self, out_dir: Path) -> None:
            (Path(out_dir) / "adapter_config.json").write_text("{}", encoding="utf-8")
            (Path(out_dir) / "adapter_model.safetensors").write_bytes(b"weights")

    mini_model = MiniPeftLM()
    initial_lora = mini_model.lora_B.weight.detach().clone()
    rollout_counter = {"n": 0}

    class FakePipeline:
        def __init__(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
            self.model = mini_model
            self.tokenizer = MiniTokenizer()

        def generate_step(self, *args, **kwargs) -> str:  # type: ignore[no-untyped-def]
            # Alternate correct vs incorrect SQL across rollouts to produce non-zero group variance
            idx = rollout_counter["n"]
            rollout_counter["n"] += 1
            if idx % 2 == 0:
                return "<final_answer>SELECT name FROM users;</final_answer>"
            return "<final_answer>SELECT id FROM nonexistent_table;</final_answer>"

    monkeypatch.setattr(train_rlvr_mod, "NL2SQLPipeline", FakePipeline)

    out_dir = tmp_path / f"out_{algo}_{gating_mode}_{privileged_schema}"
    cfg = OmegaConf.create(
        {
            "paths": {"processed_dir": str(processed_dir)},
            "training": {
                "algorithm": algo,
                "output_dir": str(out_dir),
                "num_rollouts_per_prompt": 4,
                "max_turns": 2,
                "max_steps": 2,
                "save_steps": 2,
                "logging_steps": 1,
                "learning_rate": 1e-2,
                "dry_run": False,
                "report_to": "none",
                "distillation": {
                    "enabled": algo != "grpo",
                    "gating_mode": gating_mode,
                    "privileged_schema": privileged_schema,
                    "share_base_model": True,
                },
            },
            "reward": {
                "float_tolerance": 0.0001,
                "use_test_suite": False,
            },
        }
    )

    telemetry = run_rlvr_training(cfg)

    assert telemetry["status"] == "training_completed"
    assert telemetry["episodes_completed"] == 2
    last_metrics = telemetry["last_step_metrics"]
    assert last_metrics["effective_tokens"] > 0
    assert last_metrics["telemetry/grad_norm"] > 0.0
    # Verify LoRA weights actually updated during training!
    assert not torch.allclose(initial_lora, mini_model.lora_B.weight.detach())
    assert (out_dir / "adapter_model.safetensors").exists()
