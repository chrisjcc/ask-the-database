"""Privileged Schema Teacher for On-Policy Distillation with Verifiable Reward (OPDVR).

Manages oracle teacher forward scoring, database DDL context injection,
and zero-VRAM LoRA weight sharing as specified in Lin et al. (arXiv:2608.24696, Aug 2026).
"""

from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from ask_the_database.environment.schema_manager import SchemaManager

logger = logging.getLogger(__name__)


class PrivilegedSchemaTeacher:
    """Privileged Schema Teacher wrapper for OPDVR and GRPD policy distillation.

    The teacher is endowed with oracle DDL schema knowledge of the target database.
    When running in shared base model mode, it disables the student's LoRA adapter
    weights during the forward pass, evaluating teacher log-probabilities on student
    action tokens with zero duplicate parameter VRAM allocation.
    """

    def __init__(
        self,
        model: nn.Module | Any,
        tokenizer: Any | None = None,
        is_shared_base: bool = True,
        max_context_length: int = 4096,
        max_ddl_tokens: int = 2500,
        databases_dir: str | Path | None = None,
        teacher_adapter_name: str | None = None,
    ) -> None:
        """Initialize the Privileged Schema Teacher.

        Args:
            model: PyTorch model or Hugging Face PreTrainedModel.
            tokenizer: Optional tokenizer for token length calculations and prompt formatting.
            is_shared_base: If True, indicates the teacher shares the base model with the student
                and switches to a frozen reference adapter or disables LoRA adapters during forward passes.
            max_context_length: Maximum total context tokens supported by the teacher.
            max_ddl_tokens: Maximum token budget allocated to the injected DDL schema.
            databases_dir: Optional root directory containing SQLite database files.
            teacher_adapter_name: Optional PEFT adapter name (e.g. ``"teacher_sft"``) hosting a
                frozen SFT reference policy on the shared base model. When provided, teacher scoring
                activates this reference adapter instead of stripping LoRA weights down to the raw
                pre-SFT base model.
        """
        self.model = model
        self.tokenizer = tokenizer
        self.is_shared_base = is_shared_base
        self.max_context_length = max_context_length
        self.max_ddl_tokens = max_ddl_tokens
        self.databases_dir = Path(databases_dir) if databases_dir else None
        self.teacher_adapter_name = teacher_adapter_name

    @contextmanager
    def disable_adapter_context(self) -> Generator[None, None, None]:
        """Context manager activating the frozen reference teacher on the shared base model.

        When ``teacher_adapter_name`` is configured (Dual-Adapter Reference Teacher architecture),
        temporarily activates the frozen SFT reference adapter (e.g. ``"teacher_sft"``) and
        restores the student's trainable adapter (e.g. ``"default"``) on exit. Otherwise falls
        back to disabling LoRA adapters via ``model.disable_adapter()``.
        """
        if not self.is_shared_base:
            yield
            return

        # 0. Dual-Adapter Reference Teacher: switch to frozen SFT reference adapter on shared base
        if (
            self.teacher_adapter_name
            and hasattr(self.model, "set_adapter")
            and callable(self.model.set_adapter)
        ):
            raw_active = getattr(self.model, "active_adapter", "default")
            prev_adapter = (
                raw_active[0]
                if isinstance(raw_active, list | tuple) and raw_active
                else (str(raw_active) if raw_active else "default")
            )
            self.model.set_adapter(self.teacher_adapter_name)
            try:
                yield
            finally:
                self.model.set_adapter(prev_adapter)
                if hasattr(self.model, "named_parameters"):
                    for p_name, p in self.model.named_parameters():
                        if "lora_" in p_name:
                            p.requires_grad = self.teacher_adapter_name not in p_name
            return

        # 1. Standard Hugging Face PEFT model interface (when base model is already SFT-merged)
        if hasattr(self.model, "disable_adapter") and callable(self.model.disable_adapter):
            with self.model.disable_adapter():
                yield
            return

        # 2. Check inner model if wrapped (e.g. DataParallel, custom container)
        inner = getattr(self.model, "module", None) or getattr(self.model, "base_model", None)
        if (
            inner is not None
            and hasattr(inner, "disable_adapter")
            and callable(inner.disable_adapter)
        ):
            with inner.disable_adapter():
                yield
            return

        # Fallback: if not a PEFT model or adapter disabling not required
        yield

    def resolve_database_path(self, db_id: str) -> Path | None:
        """Resolve path to SQLite database by db_id."""
        candidate_dirs = []
        if self.databases_dir and self.databases_dir.exists():
            candidate_dirs.append(self.databases_dir)
        default_dir = Path("data/databases")
        if default_dir.exists():
            candidate_dirs.append(default_dir)

        for base_dir in candidate_dirs:
            # Check db_id/db_id.sqlite
            p1 = base_dir / db_id / f"{db_id}.sqlite"
            if p1.exists():
                return p1
            # Check db_id.sqlite
            p2 = base_dir / f"{db_id}.sqlite"
            if p2.exists():
                return p2
            # Check glob match
            matches = list(base_dir.glob(f"**/{db_id}.sqlite"))
            if matches:
                return matches[0]

        return None

    def extract_schema_ddl(
        self,
        db_id: str | None = None,
        db_path: str | Path | None = None,
        gold_tables: list[str] | None = None,
    ) -> str:
        """Extract schema DDL summary using SchemaManager, optionally filtered to gold_tables.

        When ``gold_tables`` is provided (e.g. from SQL-Zero enterprise task synthesis over
        20-80+ table Spider 2.0-DBT schemas), extracts compact Gold-Subgraph DDL containing
        only the referenced physical tables so teacher prompts remain within ``max_ddl_tokens``.
        """
        resolved_path: Path | None = None
        if db_path:
            resolved_path = Path(db_path)
        elif db_id:
            resolved_path = self.resolve_database_path(db_id)

        if resolved_path and resolved_path.exists():
            if gold_tables:
                try:
                    import sqlite3

                    wanted = {t.lower() for t in gold_tables if t}
                    conn = sqlite3.connect(f"file:{resolved_path.resolve()}?mode=ro", uri=True)
                    try:
                        rows = conn.execute(
                            "SELECT name, sql FROM sqlite_master "
                            "WHERE type='table' AND sql IS NOT NULL ORDER BY name"
                        ).fetchall()
                    finally:
                        conn.close()
                    selected_ddls = [
                        str(ddl).strip() for name, ddl in rows if str(name).lower() in wanted
                    ]
                    if selected_ddls:
                        return "\n\n".join(selected_ddls)
                except Exception as e:
                    logger.warning(
                        "Failed to extract Gold-Subgraph DDL for %s from %s: %s; falling back to full schema.",
                        gold_tables,
                        resolved_path,
                        e,
                    )

            try:
                manager = SchemaManager(str(resolved_path))
                return manager.get_schema_summary()
            except Exception as e:
                logger.warning("Failed to extract schema from %s: %s", resolved_path, e)

        return ""

    def truncate_ddl_if_needed(self, schema_ddl: str) -> str:
        """Ensure schema DDL does not exceed max_ddl_tokens budget."""
        if not schema_ddl:
            return ""

        # Approximate token count (1 token ~= 4 characters or tokenizer length)
        token_count: int
        if self.tokenizer is not None and hasattr(self.tokenizer, "encode"):
            try:
                token_count = len(self.tokenizer.encode(schema_ddl, add_special_tokens=False))
            except Exception:
                token_count = len(schema_ddl) // 4
        else:
            token_count = len(schema_ddl) // 4

        if token_count <= self.max_ddl_tokens:
            return schema_ddl

        # Budget exceeded: truncate table definitions cleanly
        logger.info(
            "Schema DDL tokens (%d) exceed max_ddl_tokens (%d); applying budget truncation.",
            token_count,
            self.max_ddl_tokens,
        )
        statements = schema_ddl.split("CREATE TABLE")
        retained: list[str] = []
        accumulated_tokens = 0

        for stmt in statements:
            if not stmt.strip():
                continue
            table_block = "CREATE TABLE" + stmt
            block_tokens = (
                len(self.tokenizer.encode(table_block, add_special_tokens=False))
                if self.tokenizer
                else len(table_block) // 4
            )
            if accumulated_tokens + block_tokens > self.max_ddl_tokens:
                retained.append("\n-- [Schema DDL truncated due to context window budget] --")
                break
            retained.append(table_block.strip())
            accumulated_tokens += block_tokens

        return "\n\n".join(retained)

    def prepare_privileged_prompt(
        self,
        base_prompt: str,
        db_id: str | None = None,
        schema_ddl: str | None = None,
        db_path: str | Path | None = None,
        gold_tables: list[str] | None = None,
    ) -> str:
        """Construct the privileged teacher prompt by injecting database DDL schema.

        Args:
            base_prompt: Unprivileged student base prompt (ChatML or plain text).
            db_id: Optional database identifier to resolve schema if schema_ddl not provided.
            schema_ddl: Optional pre-extracted raw or summarized schema DDL.
            db_path: Optional path to SQLite database.
            gold_tables: Optional list of gold-referenced table names for compact Gold-Subgraph DDL.

        Returns:
            Privileged prompt with embedded schema context.
        """
        raw_ddl = schema_ddl or self.extract_schema_ddl(
            db_id=db_id, db_path=db_path, gold_tables=gold_tables
        )
        formatted_ddl = self.truncate_ddl_if_needed(raw_ddl)

        if not formatted_ddl:
            return base_prompt

        schema_block = (
            f"=== PRIVILEGED SCHEMA CONTEXT (Oracle Teacher) ===\n"
            f"Target Database: {db_id or 'default'}\n"
            f"{formatted_ddl}\n"
            f"=================================================="
        )

        # 1. ChatML format injection: inject into system prompt before <|im_end|>
        if "<|im_start|>system" in base_prompt and "<|im_end|>" in base_prompt:
            parts = base_prompt.split("<|im_end|>", 1)
            system_part = parts[0]
            rest = parts[1]
            return f"{system_part}\n\n{schema_block}<|im_end|>{rest}"

        # 2. Standard prompt: prepend schema block before user instructions
        return f"{schema_block}\n\n{base_prompt}"

    def _resolve_model_device(self) -> torch.device | None:
        """Resolve the PyTorch device hosting the teacher model parameters."""
        dev = getattr(self.model, "device", None)
        if isinstance(dev, torch.device):
            return dev
        if isinstance(dev, str):
            return torch.device(dev)
        try:
            return next(self.model.parameters()).device
        except (StopIteration, AttributeError):
            return None

    @torch.no_grad()
    def compute_action_logprobs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        privileged_prompt_lengths: list[int] | None = None,
    ) -> torch.Tensor:
        """Compute teacher log-probabilities on tokens in input_ids.

        Automatically aligns input tensors to the model's device (e.g. CUDA) and
        scores sequences micro-batched with fused cross-entropy to avoid
        materializing large (B, L, V) logit tensors in VRAM.

        Args:
            input_ids: Input token ID tensor of shape (B, L).
            attention_mask: Optional attention mask of shape (B, L).
            privileged_prompt_lengths: Optional list of prompt prefix lengths for each batch row.
                If provided, positions corresponding to prompt tokens are set to 0.0 log-probability.

        Returns:
            Token log-probabilities tensor of shape (B, L - 1) matching next-token predictions,
            placed on the same device as the input tensor.
        """
        if input_ids.dim() != 2:
            raise ValueError(f"input_ids must be 2D tensor (B, L), got shape {input_ids.shape}")

        b, seq_len = input_ids.shape
        if seq_len < 2:
            raise ValueError(f"Sequence length must be >= 2 for next-token scoring, got {seq_len}")

        orig_device = input_ids.device
        model_device = self._resolve_model_device()
        was_training = getattr(self.model, "training", False)

        per_seq_logprobs: list[torch.Tensor] = []

        # Execute forward pass with LoRA adapters disabled when sharing base model
        with self.disable_adapter_context():
            if hasattr(self.model, "eval"):
                self.model.eval()
            try:
                for b_i in range(b):
                    sub_ids = input_ids[b_i : b_i + 1]
                    if model_device is not None and sub_ids.device != model_device:
                        sub_ids = sub_ids.to(model_device)

                    kwargs: dict[str, Any] = {}
                    if attention_mask is not None:
                        sub_attn = attention_mask[b_i : b_i + 1]
                        if model_device is not None and sub_attn.device != model_device:
                            sub_attn = sub_attn.to(model_device)
                        kwargs["attention_mask"] = sub_attn

                    outputs = self.model(sub_ids, **kwargs)
                    logits = getattr(outputs, "logits", outputs)

                    # Next-token prediction: logits at position t predict token at position t + 1
                    shift_logits = logits[:, :-1, :].float()  # (1, L - 1, V)
                    shift_targets = sub_ids[:, 1:]  # (1, L - 1)
                    if shift_targets.device != shift_logits.device:
                        shift_targets = shift_targets.to(shift_logits.device)

                    sub_logprobs = -torch.nn.functional.cross_entropy(
                        shift_logits.reshape(-1, shift_logits.size(-1)),
                        shift_targets.reshape(-1),
                        reduction="none",
                    ).reshape(1, -1)

                    per_seq_logprobs.append(sub_logprobs.to(orig_device))
                    del outputs, logits, shift_logits, shift_targets, sub_ids
            finally:
                if was_training and hasattr(self.model, "train"):
                    self.model.train()

        token_logprobs = torch.cat(per_seq_logprobs, dim=0)  # (B, L - 1)

        # Zero out prompt token positions if privileged prompt lengths are specified
        if privileged_prompt_lengths is not None:
            if len(privileged_prompt_lengths) != b:
                raise ValueError(
                    f"privileged_prompt_lengths length ({len(privileged_prompt_lengths)}) "
                    f"does not match batch size ({b})"
                )
            for i, p_len in enumerate(privileged_prompt_lengths):
                # Target at index t corresponds to input_ids[:, t + 1]
                # Tokens before index p_len are prompt tokens, so indices 0 .. p_len - 2 are prompt predictions
                prompt_cutoff = max(0, p_len - 1)
                token_logprobs[i, :prompt_cutoff] = 0.0

        return token_logprobs

    @torch.no_grad()
    def compute_aligned_logprobs_for_messages(
        self,
        rollout_histories: list[list[dict[str, str]]],
        student_padded_ids: torch.Tensor,
        db_id: str | None = None,
        db_path: str | Path | None = None,
        schema_ddl: str | None = None,
        privileged_schema: bool = False,
        max_teacher_length: int = 2048,
        gold_tables: list[str] | None = None,
    ) -> torch.Tensor:
        """Compute teacher token log-probabilities aligned 1-to-1 with student_padded_ids.

        When ``privileged_schema=True`` and a database schema DDL is available, injects
        the oracle DDL (optionally restricted to ``gold_tables`` for compact enterprise
        Gold-Subgraph DDL) into the teacher's system turn via :meth:`prepare_privileged_prompt`,
        scores the privileged trajectory, and aligns the suffix token log-probabilities back
        to the exact token positions of ``student_padded_ids[:, 1:]``.

        Args:
            rollout_histories: List of ChatML message histories for each rollout in the batch.
            student_padded_ids: Unprivileged student token IDs of shape (B, L_s).
            db_id: Database identifier for DDL lookup.
            db_path: Path to SQLite database file for DDL extraction.
            schema_ddl: Optional pre-extracted DDL string.
            privileged_schema: If True, inject full DDL schema into teacher system prompt.
            max_teacher_length: Upper token limit for privileged teacher context.
            gold_tables: Optional table whitelist for compact Gold-Subgraph DDL extraction.

        Returns:
            Aligned teacher token log-probabilities of shape (B, L_s - 1).
        """
        if not privileged_schema or self.tokenizer is None:
            return self.compute_action_logprobs(input_ids=student_padded_ids)

        raw_ddl = schema_ddl or self.extract_schema_ddl(
            db_id=db_id, db_path=db_path, gold_tables=gold_tables
        )
        formatted_ddl = self.truncate_ddl_if_needed(raw_ddl)
        if not formatted_ddl:
            return self.compute_action_logprobs(input_ids=student_padded_ids)

        b, student_len = student_padded_ids.shape
        target_len = max(1, student_len - 1)
        aligned_logprobs = torch.zeros(
            (b, target_len),
            dtype=torch.float32,
            device=student_padded_ids.device,
        )

        for b_i, messages in enumerate(rollout_histories):
            if not messages:
                continue

            # Identify unprivileged system turn vs suffix turns (user/assistant/tool)
            has_system = messages[0].get("role") == "system"
            if has_system:
                sys_block = f"<|im_start|>system\n{messages[0]['content']}<|im_end|>\n"
                suffix_msgs = messages[1:]
            else:
                sys_block = "<|im_start|>system\nYou are a database agent.<|im_end|>\n"
                suffix_msgs = messages

            priv_sys_block = self.prepare_privileged_prompt(
                base_prompt=sys_block,
                db_id=db_id,
                schema_ddl=formatted_ddl,
                db_path=db_path,
            )

            stu_sys_ids = (
                self.tokenizer.encode(sys_block, add_special_tokens=False) if has_system else []
            )
            tea_sys_ids = self.tokenizer.encode(priv_sys_block, add_special_tokens=False)

            suffix_ids: list[int] = []
            for msg in suffix_msgs:
                turn_text = f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"
                suffix_ids.extend(self.tokenizer.encode(turn_text, add_special_tokens=False))

            p = len(stu_sys_ids)
            q = len(tea_sys_ids)

            # Determine how many suffix tokens survived truncation in student_padded_ids
            k_student = max(0, min(len(suffix_ids), student_len - p))
            if k_student == 0 or q == 0:
                # Fallback to direct unprivileged scoring if system prompt exceeded student budget
                aligned_logprobs[b_i : b_i + 1] = self.compute_action_logprobs(
                    input_ids=student_padded_ids[b_i : b_i + 1]
                )
                continue

            # Keep teacher total sequence within max_teacher_length (prefer preserving suffix tokens)
            max_ctx = min(max_teacher_length, self.max_context_length)
            if q + k_student > max_ctx:
                allowed_q = max(1, max_ctx - k_student)
                if allowed_q < q:
                    tea_sys_ids = tea_sys_ids[:allowed_q]
                    q = len(tea_sys_ids)
                k_eff = min(k_student, max(0, max_ctx - q))
            else:
                k_eff = k_student

            if k_eff <= 0:
                aligned_logprobs[b_i : b_i + 1] = self.compute_action_logprobs(
                    input_ids=student_padded_ids[b_i : b_i + 1]
                )
                continue

            teacher_seq = torch.tensor(
                [tea_sys_ids + suffix_ids[:k_eff]],
                dtype=torch.long,
                device=student_padded_ids.device,
            )
            teacher_lps = self.compute_action_logprobs(input_ids=teacher_seq)  # (1, q + k_eff - 1)

            # Align target suffix token R_m:
            # - In student_padded_ids[:, 1:], R_m is at index (p - 1 + m) when p >= 1
            # - In teacher_lps, R_m is at index (q - 1 + m)
            if p >= 1:
                stu_start = p - 1
                tea_start = q - 1
                copy_len = min(k_eff, target_len - stu_start, teacher_lps.shape[1] - tea_start)
                if copy_len > 0:
                    aligned_logprobs[b_i, stu_start : stu_start + copy_len] = teacher_lps[
                        0, tea_start : tea_start + copy_len
                    ]
            else:
                # No system turn in student messages: R_1..R_{k-1} are at student indices 0..k-2
                copy_len = min(k_eff - 1, target_len, teacher_lps.shape[1] - q)
                if copy_len > 0:
                    aligned_logprobs[b_i, :copy_len] = teacher_lps[0, q : q + copy_len]

        return aligned_logprobs

    def is_weight_sharing_active(self, student_model: Any | None = None) -> bool:
        """Verify whether base weight sharing is active."""
        if not self.is_shared_base:
            return False
        if student_model is None:
            return True
        # Check direct identity or base_model unwrapping
        teacher_id = id(self.model)
        student_id = id(student_model)
        student_base = getattr(student_model, "base_model", None)
        student_base_id = id(student_base) if student_base is not None else None
        return teacher_id in (student_id, student_base_id)

    def get_parameter_memory_footprint(
        self,
        student_model: Any | None = None,
    ) -> dict[str, Any]:
        """Compute parameter counts and confirm zero extra base parameter allocations.

        Args:
            student_model: Optional student model to compare against.

        Returns:
            Dictionary with parameter counts and sharing verification status.
        """
        teacher_params = sum(p.numel() for p in self.model.parameters())
        sharing_active = self.is_weight_sharing_active(student_model)

        extra_allocated_params = 0 if sharing_active else teacher_params
        return {
            "teacher_parameter_count": teacher_params,
            "is_shared_base": self.is_shared_base,
            "weight_sharing_verified": sharing_active,
            "extra_base_parameters_allocated": extra_allocated_params,
        }


def resolve_external_teacher_device(teacher_device: str = "auto") -> str:
    """Resolve the target compute device for an external frozen teacher model.

    When ``teacher_device == "auto"`` and multiple CUDA GPUs are visible
    (e.g. ``CUDA_VISIBLE_DEVICES=0,1``), automatically dedicates ``"cuda:1"``
    to the external teacher so the trainable student has full VRAM on ``"cuda:0"``.
    """
    normalized = str(teacher_device or "auto").strip()
    if normalized.lower() != "auto":
        return normalized
    if torch.cuda.is_available():
        if torch.cuda.device_count() > 1:
            return "cuda:1"
        return "cuda:0"
    return "cpu"


def load_external_teacher_model(
    model_name_or_path: str,
    teacher_device: str = "auto",
    teacher_adapter_path: str | None = None,
    load_in_4bit: bool = False,
    load_in_8bit: bool = False,
    torch_dtype: torch.dtype | None = None,
) -> tuple[Any, Any, str]:
    """Load an external frozen causal LM teacher (e.g., 14B Privileged Teacher).

    Supports dedicated dual-GPU placement (``cuda:1``), optional 4-bit NF4 / 8-bit
    quantization via ``bitsandbytes`` for single-GPU setups, and optional PEFT LoRA
    adapter attachment. All parameters are frozen and placed in ``eval()`` mode.

    Returns:
        Tuple of ``(teacher_model, teacher_tokenizer, resolved_device)``.
    """
    import json

    from transformers import AutoModelForCausalLM, AutoTokenizer

    if load_in_4bit and load_in_8bit:
        raise ValueError("Cannot enable both teacher_load_in_4bit and teacher_load_in_8bit.")

    resolved_device = resolve_external_teacher_device(teacher_device)
    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "device_map": {"": resolved_device},
    }

    if load_in_4bit or load_in_8bit:
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as exc:
            raise ImportError(
                "Quantized external teacher loading requires 'transformers' with 'bitsandbytes'."
            ) from exc

        bnb_cls: Any = BitsAndBytesConfig
        if load_in_4bit:
            model_kwargs["quantization_config"] = bnb_cls(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        else:
            model_kwargs["quantization_config"] = bnb_cls(load_in_8bit=True)
    else:
        default_dtype = torch.bfloat16 if resolved_device.startswith("cuda") else torch.float32
        model_kwargs["torch_dtype"] = torch_dtype or default_dtype

    src_path = Path(model_name_or_path)
    adapter_to_load: str | None = teacher_adapter_path

    if src_path.is_dir() and (src_path / "adapter_config.json").exists():
        with open(src_path / "adapter_config.json", encoding="utf-8") as f:
            adapter_cfg = json.load(f)
        base_id = str(adapter_cfg.get("base_model_name_or_path", "Qwen/Qwen2.5-Coder-7B-Instruct"))
        if adapter_to_load is None:
            adapter_to_load = str(src_path)
        tokenizer_src = str(src_path) if (src_path / "tokenizer_config.json").exists() else base_id
    else:
        base_id = model_name_or_path
        tokenizer_src = model_name_or_path

    logger.info(
        "Loading external frozen teacher '%s' onto %s (4bit=%s, 8bit=%s, adapter=%s)...",
        base_id,
        resolved_device,
        load_in_4bit,
        load_in_8bit,
        adapter_to_load or "none",
    )
    teacher_tokenizer: Any = AutoTokenizer.from_pretrained(tokenizer_src, trust_remote_code=True)
    teacher_model: Any = AutoModelForCausalLM.from_pretrained(base_id, **model_kwargs)

    if adapter_to_load:
        adapter_dir = Path(adapter_to_load)
        if not (adapter_dir.is_dir() and (adapter_dir / "adapter_config.json").exists()):
            raise FileNotFoundError(
                f"Configured external teacher_adapter_path '{adapter_to_load}' does not exist "
                "or is missing adapter_config.json."
            )
        from peft import PeftModel

        teacher_model = PeftModel.from_pretrained(
            teacher_model,
            str(adapter_dir),
            is_trainable=False,
        )

    for param in teacher_model.parameters():
        param.requires_grad = False
    if hasattr(teacher_model, "eval"):
        teacher_model.eval()
    if hasattr(teacher_model, "config") and hasattr(teacher_model.config, "use_cache"):
        teacher_model.config.use_cache = False

    return teacher_model, teacher_tokenizer, resolved_device
