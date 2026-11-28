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
