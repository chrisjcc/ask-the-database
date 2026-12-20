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


def test_min_reward_std_filters_all_passing_turn_penalty_jitter() -> None:
    """Verify min_reward_std=0.15 prevents negative advantage inversion on all-passing turn-penalty groups."""
    import torch

    from ask_the_database.training.adapters.trl_grpo import (
        GRPOTrainingConfig,
        compute_policy_loss,
    )

    cfg = GRPOTrainingConfig(algorithm="grpo", enable_dynamic_sampling=True, min_reward_std=0.15)
    logps = torch.full((4, 6), -1.0, requires_grad=True)
    mask = torch.ones((4, 6))

    # Case 1: All 4 rollouts pass; variance is only from -0.05 step_penalty (std ~= 0.056 < 0.15)
    all_pass_rewards = torch.tensor([0.85, 0.90, 0.95, 1.00])
    telem_all_pass = compute_policy_loss(
        per_token_logps=logps,
        old_per_token_logps=logps.detach(),
        completion_mask=mask,
        rewards=all_pass_rewards,
        group_size=4,
        config=cfg,
    )
    assert telem_all_pass.filtered_groups_ratio == 1.0
    assert telem_all_pass.active_groups == 0

    # Case 2: Genuine pass-vs-fail group (std ~= 0.85 >> 0.15) remains active
    mixed_rewards = torch.tensor([0.90, 0.90, -0.50, -1.00])
    telem_mixed = compute_policy_loss(
        per_token_logps=logps,
        old_per_token_logps=logps.detach(),
        completion_mask=mask,
        rewards=mixed_rewards,
        group_size=4,
        config=cfg,
    )
    assert telem_mixed.filtered_groups_ratio == 0.0
    assert telem_mixed.active_groups == 1


def test_rlvr_deterministic_dataset_shuffling_mixes_databases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify run_rlvr_training deterministically shuffles grouped-by-db_id instances across steps."""
    import json
    import sqlite3

    import scripts.train_rlvr as train_rlvr_mod

    db_path = tmp_path / "mini.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE items (id INT PRIMARY KEY);")
    conn.close()

    # Construct grouped-by-db_id train.jsonl (50 db_a, then 50 db_b, then 50 db_c)
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for db_name in ("db_a", "db_b", "db_c"):
        for i in range(50):
            rows.append(
                json.dumps(
                    {
                        "question": f"Count items {i}",
                        "gold_sql": "SELECT COUNT(*) FROM items;",
                        "db_id": db_name,
                        "db_path": str(db_path),
                    }
                )
            )
    (processed_dir / "train.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")

    seen_dbs: list[str] = []

    class RecordingEnv(train_rlvr_mod.SkyRLSQLEnvironment):
        def reset(self, instance: dict[str, object]) -> str:
            seen_dbs.append(str(instance.get("db_id")))
            return super().reset(instance)

    class StubPipeline:
        def __init__(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
            self.model = None
            self.tokenizer = None

        def generate_step(self, *args, **kwargs) -> str:  # type: ignore[no-untyped-def]
            return "<final_answer>SELECT COUNT(*) FROM items;</final_answer>"

    monkeypatch.setattr(train_rlvr_mod, "SkyRLSQLEnvironment", RecordingEnv)
    monkeypatch.setattr(train_rlvr_mod, "NL2SQLPipeline", StubPipeline)

    cfg = OmegaConf.create(
        {
            "seed": 42,
            "paths": {"processed_dir": str(processed_dir)},
            "training": {
                "algorithm": "grpo",
                "output_dir": str(tmp_path / "out_shuffle"),
                "num_rollouts_per_prompt": 1,
                "max_turns": 2,
                "max_steps": 12,
                "save_steps": 12,
                "dry_run": False,
                "shuffle_dataset": True,
                "report_to": "none",
            },
            "reward": {"float_tolerance": 0.0001, "use_test_suite": False},
        }
    )

    run_rlvr_training(cfg)
    # Without shuffling, all 12 steps would only hit 'db_a'; with shuffling, multiple DBs appear
    assert len(set(seen_dbs)) >= 2


def test_grpo_training_config_parses_phase5b_teacher_fields() -> None:
    """Verify GRPOTrainingConfig parses Track A (teacher_adapter_path) and Track B (external 14B) fields."""
    from ask_the_database.training.adapters.trl_grpo import GRPOTrainingConfig

    cfg_track_a = OmegaConf.create(
        {
            "training": {
                "algorithm": "grpd",
                "distillation": {
                    "enabled": True,
                    "share_base_model": True,
                    "teacher_adapter_path": "models/rlvr/c1_pure_grpo",
                    "privileged_schema": True,
                    "gating_mode": "relu",
                },
            }
        }
    )
    parsed_a = GRPOTrainingConfig.from_dict_config(cfg_track_a)
    assert parsed_a.share_base_model is True
    assert parsed_a.teacher_adapter_path == "models/rlvr/c1_pure_grpo"
    assert parsed_a.privileged_schema is True

    cfg_track_b = OmegaConf.create(
        {
            "training": {
                "algorithm": "grpd",
                "distillation": {
                    "enabled": True,
                    "share_base_model": False,
                    "teacher_model_name_or_path": "Qwen/Qwen2.5-Coder-14B-Instruct",
                    "teacher_adapter_path": "null",
                    "teacher_device": "cuda:1",
                    "teacher_load_in_4bit": True,
                    "teacher_load_in_8bit": False,
                    "privileged_schema": True,
                },
            }
        }
    )
    parsed_b = GRPOTrainingConfig.from_dict_config(cfg_track_b)
    assert parsed_b.share_base_model is False
    assert parsed_b.teacher_model_name_or_path == "Qwen/Qwen2.5-Coder-14B-Instruct"
    assert parsed_b.teacher_adapter_path is None
    assert parsed_b.teacher_device == "cuda:1"
    assert parsed_b.teacher_load_in_4bit is True
    assert parsed_b.teacher_load_in_8bit is False


def test_rlvr_track_a_explicit_teacher_adapter_path_loads_and_trains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Track A loads explicit teacher_adapter_path (e.g. C1), keeps it frozen, and updates student."""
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

    # Fake C1 RLVR adapter directory on disk
    c1_adapter_dir = tmp_path / "c1_pure_grpo"
    c1_adapter_dir.mkdir(parents=True, exist_ok=True)
    (c1_adapter_dir / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")

    class MiniTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [(abs(hash(tok)) % 60) + 1 for tok in text.split()] or [1]

        def save_pretrained(self, out_dir: Path) -> None:
            (Path(out_dir) / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    class DualAdapterMiniLM(nn.Module):
        def __init__(self, vocab_size: int = 64, d_model: int = 16) -> None:
            super().__init__()
            self.peft_config = {"default": {}}
            self.active_adapter = "default"
            self.loaded_adapters: list[tuple[str, str, bool]] = []
            self.emb = nn.Embedding(vocab_size, d_model)
            self.base_proj = nn.Linear(d_model, vocab_size)
            self.lora_default = nn.Linear(d_model, vocab_size, bias=False)
            self.lora_teacher_sft = nn.Linear(d_model, vocab_size, bias=False)
            for p in self.emb.parameters():
                p.requires_grad = False
            for p in self.base_proj.parameters():
                p.requires_grad = False
            nn.init.normal_(self.lora_default.weight, std=0.05)
            nn.init.normal_(self.lora_teacher_sft.weight, std=0.08)
            self.lora_default.weight.requires_grad = False
            self.lora_teacher_sft.weight.requires_grad = False

        def load_adapter(self, path: str, adapter_name: str, is_trainable: bool = False) -> None:
            self.loaded_adapters.append((path, adapter_name, is_trainable))
            self.peft_config[adapter_name] = {}

        def set_adapter(self, adapter_name: str) -> None:
            self.active_adapter = adapter_name

        def forward(
            self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
        ) -> SimpleNamespace:
            h = self.emb(input_ids)
            h_ctx = torch.cumsum(h, dim=1) / torch.arange(
                1, h.shape[1] + 1, device=h.device, dtype=h.dtype
            ).view(1, -1, 1)
            adapter_head = (
                self.lora_teacher_sft if self.active_adapter == "teacher_sft" else self.lora_default
            )
            return SimpleNamespace(logits=self.base_proj(h_ctx) + adapter_head(h_ctx))

        def save_pretrained(
            self, out_dir: Path, selected_adapters: list[str] | None = None
        ) -> None:
            (Path(out_dir) / "adapter_config.json").write_text("{}", encoding="utf-8")
            (Path(out_dir) / "adapter_model.safetensors").write_bytes(b"weights")

    model = DualAdapterMiniLM()
    init_student = model.lora_default.weight.detach().clone()
    init_teacher = model.lora_teacher_sft.weight.detach().clone()
    rollout_n = {"i": 0}

    class FakePipeline:
        def __init__(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
            self.model = model
            self.tokenizer = MiniTok()

        def generate_step(self, *args, **kwargs) -> str:  # type: ignore[no-untyped-def]
            idx = rollout_n["i"]
            rollout_n["i"] += 1
            if idx % 2 == 0:
                return "<final_answer>SELECT name FROM users;</final_answer>"
            return "<final_answer>SELECT id FROM nonexistent_table;</final_answer>"

    monkeypatch.setattr(train_rlvr_mod, "NL2SQLPipeline", FakePipeline)

    out_dir = tmp_path / "out_track_a"
    cfg = OmegaConf.create(
        {
            "paths": {"processed_dir": str(processed_dir)},
            "training": {
                "algorithm": "grpd",
                "output_dir": str(out_dir),
                "num_rollouts_per_prompt": 4,
                "max_turns": 2,
                "max_steps": 1,
                "save_steps": 1,
                "logging_steps": 1,
                "learning_rate": 1e-2,
                "dry_run": False,
                "report_to": "none",
                "distillation": {
                    "enabled": True,
                    "share_base_model": True,
                    "teacher_adapter_path": str(c1_adapter_dir),
                    "privileged_schema": True,
                    "gating_mode": "relu",
                },
            },
            "reward": {"float_tolerance": 0.0001, "use_test_suite": False},
        }
    )

    telemetry = run_rlvr_training(cfg)
    assert telemetry["status"] == "training_completed"
    # Verify C1 adapter was explicitly loaded as frozen teacher_sft
    assert model.loaded_adapters == [(str(c1_adapter_dir), "teacher_sft", False)]
    assert model.lora_teacher_sft.weight.requires_grad is False
    assert torch.allclose(init_teacher, model.lora_teacher_sft.weight.detach())
    assert not torch.allclose(init_student, model.lora_default.weight.detach())
    assert "mean_log_ratio" in telemetry["last_step_metrics"]


def test_rlvr_track_a_missing_teacher_adapter_path_raises(tmp_path: Path) -> None:
    """Verify nonexistent explicit teacher_adapter_path fails loudly instead of falling back to C0."""
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.create(
        {
            "paths": {"processed_dir": str(processed_dir)},
            "training": {
                "algorithm": "grpd",
                "output_dir": str(tmp_path / "out_missing_teacher"),
                "max_steps": 1,
                "dry_run": False,
                "report_to": "none",
                "distillation": {
                    "enabled": True,
                    "share_base_model": True,
                    "teacher_adapter_path": str(tmp_path / "does_not_exist"),
                    "privileged_schema": True,
                },
            },
        }
    )
    with pytest.raises(FileNotFoundError, match="teacher_adapter_path"):
        run_rlvr_training(cfg)


def test_rlvr_track_b_external_14b_teacher_trains_student_and_keeps_teacher_frozen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Track B (share_base_model=False) loads external frozen teacher and updates student LoRA."""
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

    class MiniTok:
        vocab_size = 64

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [(abs(hash(tok)) % 60) + 1 for tok in text.split()] or [1]

        def save_pretrained(self, out_dir: Path) -> None:
            (Path(out_dir) / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    class StudentPeftLM(nn.Module):
        def __init__(self, vocab_size: int = 64, d_model: int = 16) -> None:
            super().__init__()
            self.peft_config = {"default": {}}
            self.emb = nn.Embedding(vocab_size, d_model)
            self.base_proj = nn.Linear(d_model, vocab_size)
            self.lora_B = nn.Linear(d_model, vocab_size, bias=False)
            for p in self.emb.parameters():
                p.requires_grad = False
            for p in self.base_proj.parameters():
                p.requires_grad = False
            nn.init.normal_(self.lora_B.weight, std=0.05)
            self.lora_B.weight.requires_grad = False

        def forward(
            self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
        ) -> SimpleNamespace:
            h = self.emb(input_ids)
            return SimpleNamespace(logits=self.base_proj(h) + self.lora_B(h))

        def save_pretrained(self, out_dir: Path) -> None:
            (Path(out_dir) / "adapter_config.json").write_text("{}", encoding="utf-8")
            (Path(out_dir) / "adapter_model.safetensors").write_bytes(b"weights")

    class ExternalTeacherLM(nn.Module):
        def __init__(self, vocab_size: int = 64, d_model: int = 24) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab_size, d_model)
            self.head = nn.Linear(d_model, vocab_size)
            for p in self.parameters():
                p.requires_grad = False

        def forward(
            self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
        ) -> SimpleNamespace:
            h = self.emb(input_ids)
            h_ctx = torch.cumsum(h, dim=1) / torch.arange(
                1, h.shape[1] + 1, device=h.device, dtype=h.dtype
            ).view(1, -1, 1)
            return SimpleNamespace(logits=self.head(h_ctx))

    student_model = StudentPeftLM()
    init_student_lora = student_model.lora_B.weight.detach().clone()
    ext_teacher = ExternalTeacherLM()
    init_teacher_head = ext_teacher.head.weight.detach().clone()

    loader_calls: list[dict[str, object]] = []

    def fake_load_external_teacher(**kwargs: object) -> tuple[nn.Module, MiniTok, str]:
        loader_calls.append(dict(kwargs))
        return ext_teacher, MiniTok(), "cpu"

    rollout_n = {"i": 0}

    class FakePipeline:
        def __init__(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
            self.model = student_model
            self.tokenizer = MiniTok()

        def generate_step(self, *args, **kwargs) -> str:  # type: ignore[no-untyped-def]
            idx = rollout_n["i"]
            rollout_n["i"] += 1
            if idx % 2 == 0:
                return "<final_answer>SELECT name FROM users;</final_answer>"
            return "<final_answer>SELECT id FROM nonexistent_table;</final_answer>"

    monkeypatch.setattr(train_rlvr_mod, "NL2SQLPipeline", FakePipeline)
    monkeypatch.setattr(train_rlvr_mod, "load_external_teacher_model", fake_load_external_teacher)

    out_dir = tmp_path / "out_track_b"
    cfg = OmegaConf.create(
        {
            "paths": {"processed_dir": str(processed_dir)},
            "training": {
                "algorithm": "grpd",
                "output_dir": str(out_dir),
                "num_rollouts_per_prompt": 4,
                "max_turns": 2,
                "max_steps": 1,
                "save_steps": 1,
                "logging_steps": 1,
                "learning_rate": 1e-2,
                "dry_run": False,
                "report_to": "none",
                "distillation": {
                    "enabled": True,
                    "share_base_model": False,
                    "teacher_model_name_or_path": "Qwen/Qwen2.5-Coder-14B-Instruct",
                    "teacher_device": "auto",
                    "privileged_schema": True,
                    "gating_mode": "relu",
                },
            },
            "reward": {"float_tolerance": 0.0001, "use_test_suite": False},
        }
    )

    telemetry = run_rlvr_training(cfg)
    assert telemetry["status"] == "training_completed"
    assert len(loader_calls) == 1
    assert loader_calls[0]["model_name_or_path"] == "Qwen/Qwen2.5-Coder-14B-Instruct"
    assert not torch.allclose(init_student_lora, student_model.lora_B.weight.detach())
    assert torch.allclose(init_teacher_head, ext_teacher.head.weight.detach())
    assert "mean_log_ratio" in telemetry["last_step_metrics"]


def test_rlvr_enterprise_curriculum_mix_and_gold_tables_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Phase 3 train_dataset_path + anchor_dataset_path mixing and gold_tables forwarding."""
    import json
    import sqlite3

    import scripts.train_rlvr as train_rlvr_mod

    db_path = tmp_path / "ent.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE sales (id INT PRIMARY KEY, amount REAL);")
    conn.execute("CREATE TABLE unused_big (id INT PRIMARY KEY, note TEXT);")
    conn.execute("INSERT INTO sales VALUES (1, 10.0);")
    conn.close()

    ent_path = tmp_path / "enterprise_synthesized.jsonl"
    anchor_path = tmp_path / "spider1_train.jsonl"
    ent_rows = [
        json.dumps(
            {
                "question": f"Enterprise query {i}",
                "gold_sql": "SELECT SUM(amount) FROM sales;",
                "db_id": f"dbt_db_{i}",
                "db_path": str(db_path),
                "gold_tables": ["sales"],
            }
        )
        for i in range(10)
    ]
    anchor_rows = [
        json.dumps(
            {
                "question": f"Spider anchor {i}",
                "gold_sql": "SELECT COUNT(*) FROM sales;",
                "db_id": f"spider_db_{i}",
                "db_path": str(db_path),
            }
        )
        for i in range(10)
    ]
    ent_path.write_text("\n".join(ent_rows) + "\n", encoding="utf-8")
    anchor_path.write_text("\n".join(anchor_rows) + "\n", encoding="utf-8")

    seen_db_ids: list[str] = []

    class RecordingEnv(train_rlvr_mod.SkyRLSQLEnvironment):
        def reset(self, instance: dict[str, object]) -> str:
            seen_db_ids.append(str(instance.get("db_id")))
            return super().reset(instance)

    class StubPipeline:
        def __init__(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
            self.model = None
            self.tokenizer = None

        def generate_step(self, *args, **kwargs) -> str:  # type: ignore[no-untyped-def]
            return "<final_answer>SELECT SUM(amount) FROM sales;</final_answer>"

    monkeypatch.setattr(train_rlvr_mod, "SkyRLSQLEnvironment", RecordingEnv)
    monkeypatch.setattr(train_rlvr_mod, "NL2SQLPipeline", StubPipeline)

    cfg = OmegaConf.create(
        {
            "seed": 42,
            "training": {
                "algorithm": "grpo",
                "output_dir": str(tmp_path / "out_ent_mix"),
                "train_dataset_path": str(ent_path),
                "anchor_dataset_path": str(anchor_path),
                "anchor_mix_ratio": 0.30,
                "shuffle_dataset": True,
                "num_rollouts_per_prompt": 1,
                "max_turns": 2,
                "max_steps": 14,
                "save_steps": 14,
                "dry_run": False,
                "report_to": "none",
            },
            "reward": {"float_tolerance": 0.0001, "use_test_suite": False},
        }
    )

    run_rlvr_training(cfg)
    assert any(d.startswith("dbt_db_") for d in seen_db_ids)
    assert any(d.startswith("spider_db_") for d in seen_db_ids)
