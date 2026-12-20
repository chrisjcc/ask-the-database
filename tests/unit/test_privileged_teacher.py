"""Unit tests for PrivilegedSchemaTeacher in OPDVR distillation.

Validates:
    - Privileged DDL schema prompt preparation and context injection.
    - ChatML and standard prompt formatting.
    - Token budget truncation under context constraints.
    - Token-level log-probability computation with next-token alignment.
    - LoRA adapter disabling during teacher forward passes.
    - Zero duplicate parameter allocation verification (shared base mode).
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from ask_the_database.training.privileged_teacher import PrivilegedSchemaTeacher


class DummyTokenizer:
    """Lightweight dummy tokenizer for testing."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Simple whitespace splitting for testing
        return [hash(w) % 1000 for w in text.split()]

    def decode(self, token_ids: list[int]) -> str:
        return " ".join(str(t) for t in token_ids)

    def __call__(
        self,
        text: str,
        return_offsets_mapping: bool = False,
        add_special_tokens: bool = False,
    ) -> dict[str, Any]:
        words = text.split()
        input_ids = [hash(w) % 1000 for w in words]
        res: dict[str, Any] = {"input_ids": input_ids}
        if return_offsets_mapping:
            offsets = []
            curr = 0
            for w in words:
                start = text.find(w, curr)
                end = start + len(w)
                offsets.append((start, end))
                curr = end
            res["offset_mapping"] = offsets
        return res


class DummyCausalLM(nn.Module):
    """Simple model returning predictable logits for testing logprobs."""

    def __init__(self, vocab_size: int = 100, hidden_dim: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.head = nn.Linear(hidden_dim, vocab_size, bias=False)
        self.adapter_disabled = False

    @contextmanager
    def disable_adapter(self) -> Generator[None, None, None]:
        prev = self.adapter_disabled
        self.adapter_disabled = True
        try:
            yield
        finally:
            self.adapter_disabled = prev

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> Any:
        hidden = self.embed(input_ids)
        logits = self.head(hidden)

        class Output:
            pass

        out = Output()
        out.logits = logits  # type: ignore[attr-defined]
        return out


class TestPrivilegedSchemaTeacher:
    """Test suite for PrivilegedSchemaTeacher."""

    def test_prepare_privileged_prompt_chatml(self) -> None:
        """Verify schema DDL is injected into system turn of ChatML prompts."""
        model = DummyCausalLM()
        teacher = PrivilegedSchemaTeacher(model=model, is_shared_base=True)

        base_prompt = (
            "<|im_start|>system\nYou are a database assistant.<|im_end|>\n"
            "<|im_start|>user\nFind total sales.<|im_end|>"
        )
        sample_ddl = "CREATE TABLE sales (id INT PRIMARY KEY, amount FLOAT);"

        privileged = teacher.prepare_privileged_prompt(
            base_prompt=base_prompt,
            db_id="sales_db",
            schema_ddl=sample_ddl,
        )

        assert "=== PRIVILEGED SCHEMA CONTEXT (Oracle Teacher) ===" in privileged
        assert "Target Database: sales_db" in privileged
        assert sample_ddl in privileged
        assert privileged.startswith("<|im_start|>system\nYou are a database assistant.")
        assert "<|im_start|>user\nFind total sales.<|im_end|>" in privileged

    def test_prepare_privileged_prompt_standard(self) -> None:
        """Verify schema DDL is prepended to non-ChatML prompts."""
        model = DummyCausalLM()
        teacher = PrivilegedSchemaTeacher(model=model, is_shared_base=True)

        base_prompt = "Question: Find total sales in department 3."
        sample_ddl = "CREATE TABLE employees (id INT, dept_id INT);"

        privileged = teacher.prepare_privileged_prompt(
            base_prompt=base_prompt,
            db_id="corp_db",
            schema_ddl=sample_ddl,
        )

        assert privileged.startswith("=== PRIVILEGED SCHEMA CONTEXT (Oracle Teacher) ===")
        assert "Question: Find total sales in department 3." in privileged

    def test_prepare_privileged_prompt_empty_ddl_fallback(self) -> None:
        """When no DDL is found or provided, base prompt is returned unchanged."""
        model = DummyCausalLM()
        teacher = PrivilegedSchemaTeacher(model=model, is_shared_base=True)

        base_prompt = "Select all customers."
        res = teacher.prepare_privileged_prompt(base_prompt, db_id="nonexistent_db")
        assert res == base_prompt

    def test_truncate_ddl_under_budget(self) -> None:
        """Verify DDL exceeding max_ddl_tokens is truncated cleanly."""
        model = DummyCausalLM()
        tokenizer = DummyTokenizer()
        teacher = PrivilegedSchemaTeacher(
            model=model,
            tokenizer=tokenizer,
            max_ddl_tokens=10,  # Strict small token budget
        )

        long_ddl = (
            "CREATE TABLE t1 (c1 INT, c2 TEXT, c3 FLOAT);\n\n"
            "CREATE TABLE t2 (c1 INT, c2 TEXT, c3 FLOAT, c4 VARCHAR(255));\n\n"
            "CREATE TABLE t3 (c1 INT PRIMARY KEY);"
        )

        truncated = teacher.truncate_ddl_if_needed(long_ddl)
        assert "CREATE TABLE t1" in truncated
        assert "[Schema DDL truncated due to context window budget]" in truncated
        assert "CREATE TABLE t3" not in truncated

    def test_compute_action_logprobs_shape_and_values(self) -> None:
        """Verify compute_action_logprobs returns (B, L - 1) token log-probabilities."""
        model = DummyCausalLM(vocab_size=50)
        teacher = PrivilegedSchemaTeacher(model=model, is_shared_base=True)

        # Batch of 2 sequences, each of length 6
        input_ids = torch.tensor(
            [
                [1, 5, 12, 19, 23, 4],
                [2, 8, 14, 20, 25, 7],
            ],
            dtype=torch.long,
        )

        logprobs = teacher.compute_action_logprobs(input_ids)
        assert logprobs.shape == (2, 5)  # (B, L - 1)
        # Log probabilities must be <= 0.0
        assert torch.all(logprobs <= 0.0)
        assert not torch.isnan(logprobs).any()

    def test_compute_action_logprobs_prompt_zeroing(self) -> None:
        """Verify prompt positions receive 0.0 log-probability when prompt lengths are given."""
        model = DummyCausalLM(vocab_size=50)
        teacher = PrivilegedSchemaTeacher(model=model, is_shared_base=True)

        input_ids = torch.tensor(
            [
                [1, 5, 12, 19, 23, 4],  # Length 6, prompt length 3
                [2, 8, 14, 20, 25, 7],  # Length 6, prompt length 4
            ],
            dtype=torch.long,
        )

        # Row 0: prompt length 3 -> prompt targets are indices 0, 1 -> zeroed
        # Row 1: prompt length 4 -> prompt targets are indices 0, 1, 2 -> zeroed
        logprobs = teacher.compute_action_logprobs(
            input_ids,
            privileged_prompt_lengths=[3, 4],
        )

        assert logprobs.shape == (2, 5)
        # Row 0 prompt positions
        assert torch.all(logprobs[0, :2] == 0.0)
        assert logprobs[0, 2] < 0.0  # completion target at pos 2
        # Row 1 prompt positions
        assert torch.all(logprobs[1, :3] == 0.0)
        assert logprobs[1, 3] < 0.0

    def test_lora_weight_sharing_adapter_disabling(self) -> None:
        """Verify teacher disables LoRA adapter during forward scoring."""
        model = DummyCausalLM()
        teacher = PrivilegedSchemaTeacher(model=model, is_shared_base=True)

        assert not model.adapter_disabled
        input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

        # Forward pass should temporarily disable adapter
        _ = teacher.compute_action_logprobs(input_ids)
        # After forward, state should be restored
        assert not model.adapter_disabled

    def test_parameter_memory_footprint_zero_extra_vram(self) -> None:
        """Verify shared base model reports zero extra base parameter allocations."""
        student_model = DummyCausalLM()
        teacher = PrivilegedSchemaTeacher(model=student_model, is_shared_base=True)

        footprint = teacher.get_parameter_memory_footprint(student_model=student_model)
        assert footprint["is_shared_base"] is True
        assert footprint["weight_sharing_verified"] is True
        assert footprint["extra_base_parameters_allocated"] == 0

    def test_unshared_base_reports_extra_parameters(self) -> None:
        """When teacher is independent model, reports its own parameters."""
        student_model = DummyCausalLM()
        separate_teacher_model = DummyCausalLM()
        teacher = PrivilegedSchemaTeacher(model=separate_teacher_model, is_shared_base=False)

        footprint = teacher.get_parameter_memory_footprint(student_model=student_model)
        assert footprint["is_shared_base"] is False
        assert footprint["weight_sharing_verified"] is False
        assert footprint["extra_base_parameters_allocated"] > 0

    def test_extract_schema_ddl_from_sqlite_file(self, tmp_path: Path) -> None:
        """Verify schema extraction works against actual SQLite database file."""
        import sqlite3

        db_path = tmp_path / "test_store.sqlite"
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE products (product_id INT PRIMARY KEY, name TEXT, price FLOAT);")
        conn.execute("CREATE TABLE orders (order_id INT PRIMARY KEY, product_id INT);")
        conn.close()

        model = DummyCausalLM()
        teacher = PrivilegedSchemaTeacher(model=model, is_shared_base=True)

        ddl = teacher.extract_schema_ddl(db_path=db_path)
        assert "CREATE TABLE products" in ddl
        assert "CREATE TABLE orders" in ddl

    def test_compute_aligned_logprobs_for_messages_privileged_vs_unprivileged(
        self, tmp_path: Path
    ) -> None:
        """Verify privileged DDL injection aligns suffix token logprobs to student length."""
        import sqlite3

        from ask_the_database.training.action_masking import ActionMaskGenerator

        db_path = tmp_path / "shop.sqlite"
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE items (id INT PRIMARY KEY, title TEXT, cost REAL);")
        conn.close()

        class ContextAwareLM(nn.Module):
            """Tiny causal LM whose logits depend on prefix context via cumulative mean."""

            def __init__(self, vocab_size: int = 1000, hidden_dim: int = 16) -> None:
                super().__init__()
                self.embed = nn.Embedding(vocab_size, hidden_dim)
                self.head = nn.Linear(hidden_dim, vocab_size)

            def forward(
                self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
            ) -> Any:
                emb = self.embed(input_ids)
                # Cumulative sum ensures prefix DDL changes downstream suffix logits
                ctx = torch.cumsum(emb, dim=1) / torch.arange(
                    1, emb.shape[1] + 1, device=emb.device, dtype=emb.dtype
                ).view(1, -1, 1)
                logits = self.head(ctx)

                class Output:
                    pass

                out = Output()
                out.logits = logits  # type: ignore[attr-defined]
                return out

        tokenizer = DummyTokenizer()
        model = ContextAwareLM()
        model.train()
        teacher = PrivilegedSchemaTeacher(model=model, tokenizer=tokenizer, is_shared_base=True)

        messages = [
            {"role": "system", "content": "You are a database agent."},
            {"role": "user", "content": "Database: shop\nQuestion: list item titles"},
            {
                "role": "assistant",
                "content": "<final_answer>SELECT title FROM items;</final_answer>",
            },
        ]
        mask_gen = ActionMaskGenerator(tokenizer=tokenizer)
        student_ids, action_mask = mask_gen.generate_from_messages(messages)

        unpriv_lps = teacher.compute_aligned_logprobs_for_messages(
            rollout_histories=[messages],
            student_padded_ids=student_ids,
            db_id="shop",
            db_path=db_path,
            privileged_schema=False,
        )
        priv_lps = teacher.compute_aligned_logprobs_for_messages(
            rollout_histories=[messages],
            student_padded_ids=student_ids,
            db_id="shop",
            db_path=db_path,
            privileged_schema=True,
        )

        # Model training mode must be restored after eval() teacher pass
        assert model.training is True
        assert unpriv_lps.shape == (1, student_ids.shape[1] - 1)
        assert priv_lps.shape == (1, student_ids.shape[1] - 1)

        assistant_positions = action_mask[:, 1:].bool()
        assert assistant_positions.any()
        assert torch.all(priv_lps[assistant_positions] <= 0.0)
        # Privileged DDL context must produce strictly distinct teacher log-probabilities on action tokens
        assert not torch.allclose(priv_lps[assistant_positions], unpriv_lps[assistant_positions])

    def test_dual_adapter_reference_teacher_switching(self) -> None:
        """Verify Dual-Adapter Reference Teacher activates teacher_sft and restores default with grad flags intact."""

        class DualAdapterDummyLM(nn.Module):
            def __init__(self, vocab_size: int = 32, hidden_dim: int = 8) -> None:
                super().__init__()
                self.embed = nn.Embedding(vocab_size, hidden_dim)
                self.base_head = nn.Linear(hidden_dim, vocab_size, bias=False)
                self.lora_default = nn.Linear(hidden_dim, vocab_size, bias=False)
                self.lora_teacher_sft = nn.Linear(hidden_dim, vocab_size, bias=False)
                self.active_adapter = "default"
                self.seen_adapters: list[str] = []
                # Freeze teacher_sft, keep default trainable
                self.lora_default.weight.requires_grad = True
                self.lora_teacher_sft.weight.requires_grad = False

            def set_adapter(self, adapter_name: str) -> None:
                self.active_adapter = adapter_name

            def forward(
                self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
            ) -> Any:
                self.seen_adapters.append(self.active_adapter)
                h = self.embed(input_ids)
                if self.active_adapter == "teacher_sft":
                    logits = self.base_head(h) + self.lora_teacher_sft(h)
                else:
                    logits = self.base_head(h) + self.lora_default(h)

                class Output:
                    pass

                out = Output()
                out.logits = logits  # type: ignore[attr-defined]
                return out

        model = DualAdapterDummyLM()
        teacher = PrivilegedSchemaTeacher(
            model=model,
            is_shared_base=True,
            teacher_adapter_name="teacher_sft",
        )
        input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

        lps = teacher.compute_action_logprobs(input_ids)
        assert lps.shape == (1, 3)
        assert model.seen_adapters == ["teacher_sft"]
        assert model.active_adapter == "default"
        assert model.lora_default.weight.requires_grad is True
        assert model.lora_teacher_sft.weight.requires_grad is False

    def test_resolve_external_teacher_device_auto_and_explicit(self, monkeypatch: Any) -> None:
        """Verify resolve_external_teacher_device dedicates cuda:1 on multi-GPU hosts."""
        from ask_the_database.training.privileged_teacher import resolve_external_teacher_device

        assert resolve_external_teacher_device("cuda:1") == "cuda:1"
        assert resolve_external_teacher_device("cpu") == "cpu"

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
        assert resolve_external_teacher_device("auto") == "cuda:1"

        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        assert resolve_external_teacher_device("auto") == "cuda:0"

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert resolve_external_teacher_device("auto") == "cpu"

    def test_load_external_teacher_model_freezes_params_and_validates_quant(
        self, monkeypatch: Any
    ) -> None:
        """Verify load_external_teacher_model pins device, freezes weights, and rejects 4bit+8bit."""
        import pytest
        import transformers

        from ask_the_database.training.privileged_teacher import load_external_teacher_model

        with pytest.raises(ValueError, match="Cannot enable both"):
            load_external_teacher_model(
                "Qwen/Qwen2.5-Coder-14B-Instruct",
                load_in_4bit=True,
                load_in_8bit=True,
            )

        captured_kwargs: dict[str, Any] = {}
        dummy_teacher = DummyCausalLM(vocab_size=32, hidden_dim=8)
        dummy_teacher.train()

        def fake_from_pretrained(model_id: str, **kwargs: Any) -> Any:
            captured_kwargs["model_id"] = model_id
            captured_kwargs.update(kwargs)
            return dummy_teacher

        def fake_tok_from_pretrained(model_id: str, **kwargs: Any) -> Any:
            return DummyTokenizer()

        monkeypatch.setattr(
            transformers.AutoModelForCausalLM, "from_pretrained", fake_from_pretrained
        )
        monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", fake_tok_from_pretrained)

        model, tok, resolved_dev = load_external_teacher_model(
            "Qwen/Qwen2.5-Coder-14B-Instruct",
            teacher_device="cpu",
        )
        assert resolved_dev == "cpu"
        assert captured_kwargs["model_id"] == "Qwen/Qwen2.5-Coder-14B-Instruct"
        assert captured_kwargs["device_map"] == {"": "cpu"}
        assert model is dummy_teacher
        assert isinstance(tok, DummyTokenizer)
        assert model.training is False
        assert all(not p.requires_grad for p in model.parameters())

    def test_extract_schema_ddl_with_gold_tables_compact_subgraph(self, tmp_path: Path) -> None:
        """Verify gold_tables filters DDL strictly to referenced enterprise tables."""
        import sqlite3

        db_path = tmp_path / "enterprise_wide.sqlite"
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE customers (id INT PRIMARY KEY, region TEXT);")
        conn.execute("CREATE TABLE orders (id INT PRIMARY KEY, customer_id INT, total REAL);")
        conn.execute("CREATE TABLE audit_logs_unused (id INT PRIMARY KEY, blob_payload TEXT);")
        conn.close()

        teacher = PrivilegedSchemaTeacher(model=DummyCausalLM(), is_shared_base=True)
        compact_ddl = teacher.extract_schema_ddl(
            db_path=db_path, gold_tables=["customers", "orders"]
        )
        assert "CREATE TABLE customers" in compact_ddl
        assert "CREATE TABLE orders" in compact_ddl
        assert "audit_logs_unused" not in compact_ddl
