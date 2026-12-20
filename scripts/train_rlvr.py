"""CLI entrypoint for Multi-Turn RLVR (Reinforcement Learning with Verifiable Rewards) Agent Training."""

import contextlib
import json
import logging
from pathlib import Path
from typing import Any

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from ask_the_database.inference.pipeline import NL2SQLPipeline
from ask_the_database.rewards.multi_turn_reward import MultiTurnRewardEvaluator
from ask_the_database.rewards.rubric import SQLRewardRubric
from ask_the_database.training.adapters.base import RolloutBatch
from ask_the_database.training.adapters.skyrl_adapter import SkyRLSQLEnvironment
from ask_the_database.training.adapters.trl_grpo import (
    TRLGRPOAdapter,
    compute_group_normalized_rewards,
)
from ask_the_database.training.privileged_teacher import (
    load_external_teacher_model,
    resolve_external_teacher_device,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def run_rlvr_training(cfg: DictConfig) -> dict[str, Any]:
    """Execute multi-turn RLVR training loop or dry-run validation."""
    logger.info("Initializing Multi-Turn RLVR Agent Training Pipeline...")
    training_cfg = getattr(cfg, "training", cfg)
    reward_cfg = getattr(cfg, "reward", None)
    reward_evaluator = MultiTurnRewardEvaluator(config=reward_cfg)
    env = SkyRLSQLEnvironment(config=training_cfg, reward_evaluator=reward_evaluator)
    rubric = SQLRewardRubric(reward_cfg)
    adapter = TRLGRPOAdapter(cfg, rubric)

    dry_run = bool(getattr(cfg, "dry_run", False) or getattr(training_cfg, "dry_run", False))
    num_rollouts = int(getattr(training_cfg, "num_rollouts_per_prompt", 4))
    max_steps = int(getattr(training_cfg, "max_steps", 250))
    if max_steps <= 0:
        max_steps = 250
    output_dir = str(getattr(training_cfg, "output_dir", "models/rlvr/final"))
    if "sft" in output_dir:
        output_dir = "models/rlvr/final"

    telemetry: dict[str, Any] = {
        "status": "initialized",
        "dry_run": dry_run,
        "num_rollouts": num_rollouts,
        "max_steps": max_steps,
        "output_dir": output_dir,
        "episodes_completed": 0,
        "mean_rewards": [],
        "group_advantages": [],
    }

    if dry_run:
        logger.info(
            "Dry-run mode active. Validating multi-turn SkyRL environment rollouts and reward dynamics..."
        )

        import sqlite3
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as tmp_db:
            tmp_db_path = tmp_db.name

        try:
            conn = sqlite3.connect(tmp_db_path)
            conn.execute("CREATE TABLE test_table (id INTEGER PRIMARY KEY, name TEXT);")
            conn.execute("INSERT INTO test_table VALUES (1, 'item_1'), (2, 'item_2');")
            conn.commit()
            conn.close()

            mock_instances = [
                {
                    "question": "What is the total number of records?",
                    "gold_sql": "SELECT COUNT(*) FROM test_table;",
                    "db_id": "test_db",
                    "db_path": tmp_db_path,
                }
            ]

            for step in range(min(max_steps if max_steps > 0 else 5, 5)):
                instance = mock_instances[step % len(mock_instances)]
                rollout_rewards: list[float] = []

                for _ in range(num_rollouts):
                    env.reset(instance)
                    # Turn 1: inspect schema
                    _, r1, done1, _ = env.step('<tool name="inspect_schema">["test_table"]</tool>')
                    assert not done1

                    # Turn 2: final answer
                    _, r2, done2, _ = env.step(
                        "<final_answer>SELECT COUNT(*) FROM test_table;</final_answer>"
                    )
                    assert done2

                    rollout_rewards.append(r2)

                # Compute group-normalized relative advantage
                advantages = compute_group_normalized_rewards(
                    rollout_rewards, group_size=num_rollouts
                )
                mean_reward = sum(rollout_rewards) / len(rollout_rewards)

                telemetry["episodes_completed"] += 1
                telemetry["mean_rewards"].append(mean_reward)
                telemetry["group_advantages"].append(advantages)

                logger.info(
                    "Step %d/%d: Mean Reward=%.4f, Advantages=%s",
                    step + 1,
                    min(max_steps if max_steps > 0 else 5, 5),
                    mean_reward,
                    [round(a, 3) for a in advantages[:4]],
                )

            # Evaluate adapter step on mock batch and persist checkpoint
            mock_batch = RolloutBatch(
                prompts=[instance["question"]] * num_rollouts,
                completions=["SELECT COUNT(*) FROM test_table;"] * num_rollouts,
                gold_sqls=[instance["gold_sql"]] * num_rollouts,
                db_paths=[tmp_db_path] * num_rollouts,
            )
            mock_action_mask = torch.ones((num_rollouts, 16), dtype=torch.float32)
            mock_teacher_logps = torch.zeros((num_rollouts, 16), dtype=torch.float32) + 0.05
            step_metrics = adapter.train_step(
                mock_batch,
                action_mask=mock_action_mask,
                teacher_logps=mock_teacher_logps,
            )
            telemetry["last_step_metrics"] = step_metrics

            # Persist dry-run state artifacts
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            adapter.save_checkpoint(str(out_path))
            with open(out_path / "training_state.json", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "dry_run": True,
                        "episodes": telemetry["episodes_completed"],
                        "final_mean_reward": (
                            telemetry["mean_rewards"][-1] if telemetry["mean_rewards"] else 0.0
                        ),
                        "last_step_metrics": step_metrics,
                    },
                    f,
                    indent=2,
                )
            (out_path / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "base_model_name_or_path": "Qwen/Qwen2.5-Coder-7B-Instruct",
                        "r": 16,
                        "lora_alpha": 32,
                        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
                        "bias": "none",
                        "task_type": "CAUSAL_LM",
                        "dry_run": True,
                    },
                    indent=2,
                )
                + "\n"
            )
            (out_path / "adapter_model.safetensors").touch()

        finally:
            Path(tmp_db_path).unlink(missing_ok=True)

        telemetry["status"] = "dry_run_completed"
        logger.info(
            "Dry-run validation completed successfully. Artifacts saved to %s",
            output_dir,
        )
        return telemetry

    # Full Multi-Turn RLVR agent training loop over preprocessed dataset
    logger.info(
        "Executing Full Multi-Turn RLVR Agent training loop for output_dir=%s",
        output_dir,
    )
    processed_dir = Path(getattr(getattr(cfg, "paths", {}), "processed_dir", "data/processed"))
    raw_train_dataset = getattr(training_cfg, "train_dataset_path", None)
    train_path = (
        Path(str(raw_train_dataset))
        if raw_train_dataset and str(raw_train_dataset).lower() not in ("none", "null")
        else processed_dir / "train.jsonl"
    )

    instances: list[dict[str, Any]] = []
    if train_path.is_file():
        with open(train_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    instances.append(json.loads(line))
        logger.info("Loaded %d training instances from %s", len(instances), train_path)
    else:
        logger.warning(
            "Training split not found at %s. Falling back to synthetic instances.",
            train_path,
        )

    # Optional curriculum mixing (e.g., synthesized Spider 2.0-DBT tasks + Spider 1.0 anchors)
    raw_anchor_dataset = getattr(training_cfg, "anchor_dataset_path", None)
    anchor_mix_ratio = float(getattr(training_cfg, "anchor_mix_ratio", 0.0) or 0.0)
    if (
        instances
        and raw_anchor_dataset
        and str(raw_anchor_dataset).lower() not in ("none", "null")
        and 0.0 < anchor_mix_ratio < 1.0
    ):
        anchor_path = Path(str(raw_anchor_dataset))
        if anchor_path.is_file():
            import random

            anchor_rows: list[dict[str, Any]] = []
            with open(anchor_path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        anchor_rows.append(json.loads(line))
            if anchor_rows:
                seed = int(getattr(cfg, "seed", 42))
                rng_mix = random.Random(seed + 101)
                rng_mix.shuffle(anchor_rows)
                target_anchors = max(
                    1,
                    int(round(len(instances) * (anchor_mix_ratio / (1.0 - anchor_mix_ratio)))),
                )
                selected_anchors = anchor_rows[: min(target_anchors, len(anchor_rows))]
                primary_count = len(instances)
                instances.extend(selected_anchors)
                logger.info(
                    "Curriculum mix active: %d primary (%s) + %d anchor (%s) = %d total (%.1f%% anchor).",
                    primary_count,
                    train_path,
                    len(selected_anchors),
                    anchor_path,
                    len(instances),
                    (len(selected_anchors) / len(instances)) * 100.0,
                )
        else:
            logger.warning(
                "Configured anchor_dataset_path '%s' not found; proceeding with primary dataset only.",
                anchor_path,
            )

    if not instances:
        instances = [
            {
                "question": "What is the total number of records?",
                "gold_sql": "SELECT 1;",
                "db_id": "default_db",
                "db_path": ":memory:",
            }
        ]
    elif bool(getattr(training_cfg, "shuffle_dataset", True)) and len(instances) > 1:
        import random

        seed = int(getattr(cfg, "seed", 42))
        random.Random(seed).shuffle(instances)
        preview_window = min(len(instances), max_steps if max_steps > 0 else 250)
        unique_dbs_preview = len({inst.get("db_id") for inst in instances[:preview_window]})
        logger.info(
            "Deterministically shuffled %d training instances (seed=%d; %d unique databases in first %d steps).",
            len(instances),
            seed,
            unique_dbs_preview,
            preview_window,
        )

    # Initialize agent policy pipeline with explicit SFT checkpoint fallback resolution
    def _is_valid_checkpoint_dir(path_candidate: Path) -> bool:
        return path_candidate.is_dir() and (
            (path_candidate / "adapter_config.json").exists()
            or (path_candidate / "config.json").exists()
        )

    raw_model_path = getattr(training_cfg, "model_path", None)
    model_path: str | None = None
    if raw_model_path and _is_valid_checkpoint_dir(Path(str(raw_model_path))):
        model_path = str(raw_model_path)
    else:
        for candidate_sft in [
            Path("models/sft/c0_harness_zero"),
            Path("models/sft/harness_zero"),
            Path("models/sft/final"),
        ]:
            if _is_valid_checkpoint_dir(candidate_sft):
                logger.info(
                    "Configured model_path '%s' not found; resolved local SFT checkpoint '%s'.",
                    raw_model_path,
                    candidate_sft,
                )
                model_path = str(candidate_sft)
                break

    if not model_path:
        model_name = getattr(getattr(cfg, "model", {}), "name", "Qwen/Qwen2.5-Coder-7B-Instruct")
        logger.warning(
            "No local SFT checkpoint found (configured='%s'). Falling back to raw base model '%s'.",
            raw_model_path,
            model_name,
        )
        model_path = str(model_name)

    if torch.cuda.is_available():
        gpu_id = torch.cuda.current_device()
        gpu_name = torch.cuda.get_device_name(gpu_id)
        total_vram = torch.cuda.get_device_properties(gpu_id).total_memory / (1024**3)
        reserved_vram = torch.cuda.memory_reserved(gpu_id) / (1024**3)
        allocated_vram = torch.cuda.memory_allocated(gpu_id) / (1024**3)
        free_vram = total_vram - reserved_vram
        logger.info(
            "CUDA Device [%d: %s] Memory: Total=%.1f GB, Free=%.1f GB, Allocated=%.1f GB",
            gpu_id,
            gpu_name,
            total_vram,
            free_vram,
            allocated_vram,
        )
        if free_vram < 20.0:
            logger.warning(
                "Low initial free VRAM (%.1f GB < 20 GB). Another process or zombie job may be using GPU %d. Check 'nvidia-smi' or set CUDA_VISIBLE_DEVICES to a free GPU.",
                free_vram,
                gpu_id,
            )

    # Validate explicit shared-base teacher_adapter_path early (never silently fall back to C0)
    configured_teacher_adapter = adapter.grpo_config.teacher_adapter_path
    if (
        adapter.grpo_config.distillation_enabled
        and adapter.grpo_config.share_base_model
        and configured_teacher_adapter
    ):
        teacher_adapter_dir = Path(configured_teacher_adapter)
        if not (
            teacher_adapter_dir.is_dir() and (teacher_adapter_dir / "adapter_config.json").exists()
        ):
            raise FileNotFoundError(
                f"Configured distillation.teacher_adapter_path '{configured_teacher_adapter}' "
                "does not exist or is missing adapter_config.json."
            )

    # Pin student policy to cuda:0 when an external frozen teacher will run on a dedicated second GPU
    student_device = "auto"
    if (
        adapter.grpo_config.distillation_enabled
        and not adapter.grpo_config.share_base_model
        and torch.cuda.is_available()
        and torch.cuda.device_count() > 1
    ):
        student_device = "cuda:0"
        logger.info(
            "Dual-GPU external teacher mode detected (%d GPUs visible): pinning student policy to %s.",
            torch.cuda.device_count(),
            student_device,
        )

    logger.info(
        "Initializing Agent Policy with model_path=%s (device=%s)", model_path, student_device
    )
    pipeline = NL2SQLPipeline(
        model_path=model_path,
        device=student_device,
        max_turns=int(training_cfg.get("max_turns", 5)),
    )

    # Attach or unfreeze trainable PEFT LoRA adapter on agent policy
    optimizer = None
    lora_cfg = getattr(training_cfg, "lora", None)
    lora_enabled = True
    if lora_cfg is not None:
        lora_enabled = bool(getattr(lora_cfg, "enabled", True))

    teacher_adapter_name: str | None = None
    if pipeline.model is not None and lora_enabled:
        try:
            from peft import LoraConfig, PeftModel, TaskType, get_peft_model

            is_peft = isinstance(pipeline.model, PeftModel) or hasattr(
                pipeline.model, "peft_config"
            )
            if not is_peft:
                lora_r = int(getattr(lora_cfg, "r", 16)) if lora_cfg else 16
                lora_alpha = int(getattr(lora_cfg, "lora_alpha", 32)) if lora_cfg else 32
                lora_dropout = float(getattr(lora_cfg, "lora_dropout", 0.05)) if lora_cfg else 0.05
                target_modules = list(getattr(lora_cfg, "target_modules", [])) or [
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                ]
                peft_config = LoraConfig(
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    target_modules=target_modules,
                    lora_dropout=lora_dropout,
                    bias="none",
                    task_type=TaskType.CAUSAL_LM,
                )
                pipeline.model = get_peft_model(pipeline.model, peft_config)
                logger.info(
                    "Attached trainable PEFT LoRA adapter (r=%d, alpha=%d) to agent policy model.",
                    lora_r,
                    lora_alpha,
                )
            else:
                # PeftModel.from_pretrained defaults to is_trainable=False; unfreeze student LoRA below
                pass

            # Dual-Adapter Reference Teacher (shared base model):
            # - Track A (Iterative Self-Distillation): loads frozen adapter from explicit
            #   distillation.teacher_adapter_path (e.g. models/rlvr/c1_pure_grpo) alongside student "default".
            # - Phase 5A Default: loads frozen SFT reference adapter from student model_path.
            if (
                adapter.grpo_config.distillation_enabled
                and adapter.grpo_config.share_base_model
                and hasattr(pipeline.model, "load_adapter")
            ):
                ref_adapter_dir = (
                    Path(configured_teacher_adapter)
                    if configured_teacher_adapter
                    else Path(str(model_path))
                )
                if (ref_adapter_dir / "adapter_config.json").exists():
                    try:
                        pipeline.model.load_adapter(
                            str(ref_adapter_dir),
                            adapter_name="teacher_sft",
                            is_trainable=False,
                        )
                        if hasattr(pipeline.model, "set_adapter"):
                            pipeline.model.set_adapter("default")
                        teacher_adapter_name = "teacher_sft"
                        logger.info(
                            "Loaded frozen reference teacher adapter 'teacher_sft' from %s on shared base model (student initialized from %s).",
                            ref_adapter_dir,
                            model_path,
                        )
                    except Exception as ref_err:
                        if configured_teacher_adapter:
                            raise RuntimeError(
                                f"Failed to load explicit teacher_adapter_path '{ref_adapter_dir}': {ref_err}"
                            ) from ref_err
                        logger.warning(
                            "Could not load frozen SFT reference adapter 'teacher_sft': %s. Falling back to disable_adapter().",
                            ref_err,
                        )

            # Ensure only student LoRA parameters are trainable (keep frozen teacher adapter locked)
            if is_peft or teacher_adapter_name is not None:
                unfrozen_count = 0
                for param_name, param in pipeline.model.named_parameters():
                    if "lora_" in param_name:
                        is_teacher_param = (
                            teacher_adapter_name is not None and teacher_adapter_name in param_name
                        )
                        param.requires_grad = not is_teacher_param
                        if not is_teacher_param:
                            unfrozen_count += 1
                logger.info(
                    "Unfroze %d student LoRA parameter tensors on PEFT policy for RLVR fine-tuning.",
                    unfrozen_count,
                )

            if hasattr(pipeline.model, "gradient_checkpointing_enable"):
                with contextlib.suppress(Exception):
                    pipeline.model.gradient_checkpointing_enable()
                    if hasattr(pipeline.model, "enable_input_require_grads"):
                        pipeline.model.enable_input_require_grads()
                    logger.info("Enabled gradient checkpointing for policy model to minimize VRAM.")
            if hasattr(pipeline.model, "config"):
                pipeline.model.config.use_cache = False

            lr = float(training_cfg.get("learning_rate", 1.0e-5))
            trainable_params = [p for p in pipeline.model.parameters() if p.requires_grad]
            if trainable_params:
                optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
                logger.info(
                    "Initialized AdamW optimizer with %d trainable parameter tensors (lr=%.2e)",
                    len(trainable_params),
                    lr,
                )
            else:
                logger.warning(
                    "No trainable parameters found on policy model! Optimizer disabled — LoRA weights will NOT update."
                )
        except FileNotFoundError:
            raise
        except RuntimeError:
            if configured_teacher_adapter:
                raise
            logger.warning(
                "Could not attach/unfreeze PEFT LoRA adapter. Continuing in diagnostic mode."
            )
        except Exception as peft_err:
            logger.warning(
                "Could not attach/unfreeze PEFT LoRA adapter: %s. Continuing in diagnostic mode.",
                peft_err,
            )

    if adapter.grpo_config.distillation_enabled:
        if adapter.grpo_config.share_base_model:
            adapter.initialize_teacher(
                model=pipeline.model,
                tokenizer=pipeline.tokenizer,
                teacher_adapter_name=teacher_adapter_name,
            )
        else:
            # Track B: External Cross-Scale Privileged Teacher (e.g. Qwen2.5-Coder-14B-Instruct)
            planned_teacher_dev = resolve_external_teacher_device(
                adapter.grpo_config.teacher_device
            )
            if (
                torch.cuda.is_available()
                and planned_teacher_dev == "cuda:0"
                and not adapter.grpo_config.teacher_load_in_4bit
                and not adapter.grpo_config.teacher_load_in_8bit
                and "14b" in adapter.grpo_config.teacher_model_name_or_path.lower()
            ):
                gpu0_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                if gpu0_gb < 64.0:
                    logger.warning(
                        "Loading a 14B teacher in full precision on the same %.1f GB GPU as the 7B student may OOM. "
                        "Expose 2 GPUs (CUDA_VISIBLE_DEVICES=0,1) for dedicated dual-GPU bf16 placement or pass "
                        "++training.distillation.teacher_load_in_4bit=true for single-GPU NF4 scoring.",
                        gpu0_gb,
                    )

            ext_teacher_model, ext_teacher_tokenizer, resolved_teacher_dev = (
                load_external_teacher_model(
                    model_name_or_path=adapter.grpo_config.teacher_model_name_or_path,
                    teacher_device=adapter.grpo_config.teacher_device,
                    teacher_adapter_path=adapter.grpo_config.teacher_adapter_path,
                    load_in_4bit=adapter.grpo_config.teacher_load_in_4bit,
                    load_in_8bit=adapter.grpo_config.teacher_load_in_8bit,
                )
            )
            if (
                pipeline.tokenizer is not None
                and ext_teacher_tokenizer is not None
                and hasattr(pipeline.tokenizer, "vocab_size")
                and hasattr(ext_teacher_tokenizer, "vocab_size")
                and pipeline.tokenizer.vocab_size != ext_teacher_tokenizer.vocab_size
            ):
                logger.warning(
                    "Student tokenizer vocab_size (%d) differs from external teacher vocab_size (%d). "
                    "Token-level distillation requires matching tokenizer vocabularies.",
                    pipeline.tokenizer.vocab_size,
                    ext_teacher_tokenizer.vocab_size,
                )
            adapter.initialize_teacher(
                model=ext_teacher_model,
                tokenizer=pipeline.tokenizer or ext_teacher_tokenizer,
                teacher_adapter_name=None,
            )
            logger.info(
                "Attached external frozen teacher '%s' on %s (4bit=%s, 8bit=%s, privileged_schema=%s).",
                adapter.grpo_config.teacher_model_name_or_path,
                resolved_teacher_dev,
                adapter.grpo_config.teacher_load_in_4bit,
                adapter.grpo_config.teacher_load_in_8bit,
                adapter.grpo_config.privileged_schema,
            )

    from ask_the_database.training.action_masking import ActionMaskGenerator

    action_mask_gen = (
        ActionMaskGenerator(tokenizer=pipeline.tokenizer)
        if pipeline.tokenizer is not None
        else None
    )

    report_to = str(training_cfg.get("report_to", "none")).lower()
    wandb_run = None
    if report_to in ("wandb", "wandb_and_weave", "all"):
        try:
            import wandb

            run_name = Path(output_dir).name
            wandb_run = wandb.init(
                project=str(getattr(cfg, "project_name", "ask-the-database")),
                name=f"rlvr_{run_name}",
                config=OmegaConf.to_container(cfg, resolve=True),
            )
            logger.info("Initialized Weights & Biases run: rlvr_%s", run_name)
        except Exception as e:
            logger.warning(
                "Failed to initialize Weights & Biases: %s. Continuing without wandb.",
                e,
            )

    if report_to in ("weave", "wandb_and_weave", "all") or bool(
        training_cfg.get("weave", {}).get("enabled", False)
    ):
        try:
            import weave

            project_name = str(
                training_cfg.get("weave", {}).get(
                    "project", getattr(cfg, "project_name", "ask-the-database")
                )
            )
            weave.init(project_name)
            logger.info("Initialized Weave tracking project: %s", project_name)
        except Exception as e:
            logger.warning(
                "Failed to initialize Weave: %s. Continuing without weave.",
                e,
            )

    logging_steps = int(getattr(training_cfg, "logging_steps", 5))
    save_steps = int(getattr(training_cfg, "save_steps", 50))
    total_steps = max_steps if max_steps > 0 else min(len(instances), 250)

    for step in range(total_steps):
        instance = instances[step % len(instances)]
        rollout_rewards: list[float] = []
        completions: list[str] = []
        rollout_histories: list[list[dict[str, Any]]] = []
        total_turns = 0
        total_tool_calls = 0
        failed_tool_calls = 0

        for _ in range(num_rollouts):
            env.reset(instance)
            done = False
            r = 0.0
            last_action = ""
            turn_count = 0
            while not done:
                turn_count += 1
                tables = env.registry.schema_manager.get_tables() if env.registry else None
                sampling_temp = float(getattr(training_cfg, "temperature", 0.7))
                action = pipeline.generate_step(
                    messages=env.history,
                    available_tables=tables,
                    default_query=instance.get("gold_sql"),
                    do_sample=True,
                    temperature=sampling_temp,
                )
                last_action = action
                obs, r, done, _ = env.step(action)
                if "<tool" in action or "<tool_call>" in action:
                    total_tool_calls += 1
                    obs_lower = obs.lower()
                    if "error" in obs_lower or "syntax" in obs_lower or "no such" in obs_lower:
                        failed_tool_calls += 1

            total_turns += turn_count
            rollout_rewards.append(r)
            completions.append(last_action)
            rollout_histories.append(list(env.history))

        avg_turns = total_turns / max(1, num_rollouts)
        err_rate = failed_tool_calls / max(1, total_tool_calls)
        tool_efficiency = float(max(0.0, 1.0 - err_rate) / (1.0 + 0.1 * avg_turns))

        batch = RolloutBatch(
            prompts=[instance.get("question", "")] * num_rollouts,
            completions=completions,
            gold_sqls=[instance.get("gold_sql", "")] * num_rollouts,
            db_paths=[str(instance.get("db_path", ":memory:"))] * num_rollouts,
        )

        # Extract token-level action masks and teacher logps if available
        batch_action_mask = None
        batch_teacher_logps = None

        if action_mask_gen is not None and pipeline.tokenizer is not None and rollout_histories:
            try:
                mask_list = []
                ids_list = []
                for hist in rollout_histories:
                    inp_ids, a_mask = action_mask_gen.generate_from_messages(hist)
                    ids_list.append(inp_ids.squeeze(0))
                    mask_list.append(a_mask.squeeze(0))

                max_len = min(max(t.size(0) for t in ids_list), 1024)
                padded_ids = torch.zeros((len(ids_list), max_len), dtype=torch.long)
                padded_mask = torch.zeros((len(mask_list), max_len), dtype=torch.float32)
                for i, (ids, m) in enumerate(zip(ids_list, mask_list, strict=True)):
                    cur_len = min(ids.size(0), max_len)
                    padded_ids[i, :cur_len] = ids[:cur_len]
                    padded_mask[i, :cur_len] = m[:cur_len]

                batch_action_mask = padded_mask

                teacher = getattr(adapter, "teacher", None)
                if teacher is not None and pipeline.model is not None:
                    batch_teacher_logps = teacher.compute_aligned_logprobs_for_messages(
                        rollout_histories=rollout_histories,
                        student_padded_ids=padded_ids,
                        db_id=instance.get("db_id"),
                        db_path=instance.get("db_path"),
                        privileged_schema=adapter.grpo_config.privileged_schema,
                        gold_tables=instance.get("gold_tables"),
                    )
            except Exception as exc:
                logger.warning("Failed to compute dynamic action masks / teacher logps: %s", exc)

        step_metrics = adapter.train_step(
            batch,
            action_mask=batch_action_mask,
            teacher_logps=batch_teacher_logps,
            tool_interaction_efficiency=tool_efficiency,
        )

        # Execute live backpropagation and optimizer step on policy LoRA parameters
        if optimizer is not None and pipeline.model is not None and rollout_histories:
            try:
                device = next(pipeline.model.parameters()).device
                rewards_tensor = torch.tensor(rollout_rewards, dtype=torch.float32, device=device)
                num_groups = max(1, len(rollout_rewards) // num_rollouts)
                r_grouped = rewards_tensor.view(num_groups, num_rollouts)
                means = r_grouped.mean(dim=-1, keepdim=True)
                stds = r_grouped.std(dim=-1, keepdim=True, unbiased=False)

                grpo_cfg = adapter.grpo_config
                algo = grpo_cfg.algorithm.lower()
                is_dist_algo = algo in ("opd", "opdvr", "grpd")

                if grpo_cfg.enable_dynamic_sampling:
                    valid_groups = stds.squeeze(-1) > grpo_cfg.min_reward_std
                else:
                    valid_groups = torch.ones(num_groups, dtype=torch.bool, device=device)

                norm_adv = (r_grouped - means) / (stds + 1e-8)
                norm_adv = norm_adv * valid_groups.unsqueeze(-1).float()
                adv_flat = norm_adv.view(-1)

                # Binary outcome signal (+1 / -1) for Binary OPDVR (C3) and zero-variance plateau escape (H2)
                binary_outcomes = torch.where(
                    rewards_tensor > 0.0,
                    torch.ones_like(rewards_tensor),
                    -torch.ones_like(rewards_tensor),
                )

                comp_mask = (
                    padded_mask[:, 1:].to(device)
                    if padded_mask is not None
                    else torch.ones_like(padded_ids[:, 1:], dtype=torch.float32, device=device)
                )
                act_mask = (
                    batch_action_mask[:, 1:].to(device)
                    if batch_action_mask is not None
                    else comp_mask
                )
                eff_mask = comp_mask * act_mask

                # Distillation methods remain active on zero-variance plateaus using outcome-sign gating (H2)
                if is_dist_algo:
                    active_groups = torch.ones(num_groups, dtype=torch.bool, device=device)
                else:
                    active_groups = valid_groups

                group_mask = active_groups.repeat_interleave(num_rollouts).float().to(device)
                token_active_mask = eff_mask * group_mask.unsqueeze(-1)
                effective_tokens = float(token_active_mask.sum().item())

                step_metrics["effective_tokens"] = int(effective_tokens)
                step_metrics["filtered_groups_ratio"] = float(
                    1.0 - valid_groups.float().mean().item()
                )

                if effective_tokens > 0 and active_groups.any():
                    optimizer.zero_grad(set_to_none=True)
                    total_policy_loss = 0.0
                    distill_r_zero_sum = 0.0
                    distill_t1_sum = 0.0
                    distill_t2_sum = 0.0
                    distill_log_ratio_sum = 0.0
                    distill_seq_count = 0

                    for b_i in range(len(ids_list)):
                        sub_mask = token_active_mask[b_i : b_i + 1]
                        if sub_mask.sum() == 0:
                            continue

                        sub_ids = padded_ids[b_i : b_i + 1].to(device)
                        sub_targets = sub_ids[:, 1:]
                        sub_out = pipeline.model(input_ids=sub_ids)
                        sub_logits = sub_out.logits[:, :-1, :].float()

                        # Memory-fused token log probabilities: -cross_entropy computes log P(target) directly
                        sub_tok_logps = -torch.nn.functional.cross_entropy(
                            sub_logits.reshape(-1, sub_logits.size(-1)),
                            sub_targets.reshape(-1),
                            reduction="none",
                        ).reshape(1, -1)

                        del sub_out, sub_logits

                        sub_adv = adv_flat[b_i]
                        sub_bin_r = binary_outcomes[b_i]

                        if is_dist_algo:
                            from ask_the_database.training.losses import (
                                compute_conflict_diagnostics,
                                compute_grpd_token_rewards,
                                compute_opdvr_token_rewards,
                            )

                            gating_mode = grpo_cfg.gating_mode
                            if algo == "opd":
                                gating_mode = "none"
                            elif algo in ("opdvr", "grpd") and gating_mode not in (
                                "none",
                                "relu",
                                "inverse",
                            ):
                                gating_mode = "relu"

                            if batch_teacher_logps is not None:
                                sub_t = batch_teacher_logps[b_i : b_i + 1].to(device)
                                if sub_t.shape[1] > sub_tok_logps.shape[1]:
                                    sub_t = sub_t[:, : sub_tok_logps.shape[1]]
                                elif sub_t.shape[1] < sub_tok_logps.shape[1]:
                                    sub_t = torch.nn.functional.pad(
                                        sub_t, (0, sub_tok_logps.shape[1] - sub_t.shape[1])
                                    )
                            else:
                                sub_t = sub_tok_logps.detach()

                            # Symmetric log-ratio clamp bounds outlier vocabulary token spikes while
                            # preserving exact sign-aligned ReLU gating semantics (Proposition C.1)
                            clip_val = float(grpo_cfg.distillation_log_ratio_clip)
                            if clip_val > 0.0:
                                clamped_ratio = torch.clamp(
                                    sub_t - sub_tok_logps.detach(),
                                    min=-clip_val,
                                    max=clip_val,
                                )
                                eff_teacher_logps = sub_tok_logps.detach() + clamped_ratio
                            else:
                                eff_teacher_logps = sub_t

                            # Choose per-condition gating signal:
                            # - C3 (opdvr): binary outcome reward in {-1, +1}
                            # - C4/C5/C6 (grpd): group advantage A_hat, falling back to binary outcome on zero-variance stalls
                            if algo == "opdvr":
                                gate_signal = sub_bin_r.unsqueeze(0).unsqueeze(-1)
                                token_rewards = compute_opdvr_token_rewards(
                                    student_logprobs=sub_tok_logps.detach(),
                                    teacher_logprobs=eff_teacher_logps,
                                    rewards=gate_signal,
                                    gating_mode=gating_mode,
                                    eps=grpo_cfg.distillation_eps,
                                )
                            else:
                                is_zero_var_group = not bool(valid_groups[b_i // num_rollouts])
                                eff_adv = sub_bin_r if is_zero_var_group else sub_adv
                                gate_signal = eff_adv.unsqueeze(0).unsqueeze(-1)
                                token_rewards = compute_grpd_token_rewards(
                                    student_logprobs=sub_tok_logps.detach(),
                                    teacher_logprobs=eff_teacher_logps,
                                    advantages=gate_signal,
                                    gating_mode=gating_mode,
                                    eps=grpo_cfg.distillation_eps,
                                )

                            distill_weight = float(grpo_cfg.distillation_weight)
                            distill_loss = -token_rewards * sub_tok_logps

                            # Combine GRPO surrogate with scaled token-level distillation objective
                            eps = grpo_cfg.epsilon
                            ratio = torch.exp(sub_tok_logps - sub_tok_logps.detach())
                            surr1 = ratio * sub_adv
                            surr2 = torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * sub_adv
                            grpo_loss = -torch.min(surr1, surr2)

                            if gating_mode == "inverse":
                                log_diff_mag = (
                                    ((eff_teacher_logps - sub_tok_logps.detach()).abs() * sub_mask)
                                    .sum()
                                    .item()
                                )
                                token_loss = (
                                    distill_weight * distill_loss + 0.1 * grpo_loss
                                    if log_diff_mag < 1e-6
                                    else distill_weight * distill_loss
                                )
                            else:
                                token_loss = grpo_loss + distill_weight * distill_loss

                            with torch.no_grad():
                                diag = compute_conflict_diagnostics(
                                    student_logprobs=sub_tok_logps.detach(),
                                    teacher_logprobs=sub_t,
                                    advantages=gate_signal,
                                    action_mask=sub_mask,
                                    token_rewards=token_rewards,
                                    eps=grpo_cfg.distillation_eps,
                                )
                                distill_r_zero_sum += float(diag.get("r_zero_ratio", 0.0))
                                distill_t1_sum += float(diag.get("type1_conflict_ratio", 0.0))
                                distill_t2_sum += float(diag.get("type2_conflict_ratio", 0.0))
                                mask_denom = float(sub_mask.sum().clamp(min=1.0).item())
                                distill_log_ratio_sum += float(
                                    ((sub_t - sub_tok_logps.detach()) * sub_mask).sum().item()
                                    / mask_denom
                                )
                                distill_seq_count += 1
                        elif algo == "dapo":
                            clip_low = grpo_cfg.dapo_clip_low
                            clip_high = grpo_cfg.dapo_clip_high
                            ratio = torch.exp(sub_tok_logps - sub_tok_logps.detach())
                            surr1 = ratio * sub_adv
                            surr2 = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high) * sub_adv
                            token_loss = -torch.min(surr1, surr2)
                        else:
                            # Standard GRPO (C1)
                            eps = grpo_cfg.epsilon
                            ratio = torch.exp(sub_tok_logps - sub_tok_logps.detach())
                            surr1 = ratio * sub_adv
                            surr2 = torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * sub_adv
                            token_loss = -torch.min(surr1, surr2)

                        seq_loss = (token_loss * sub_mask).sum() / float(effective_tokens)
                        if seq_loss.requires_grad:
                            seq_loss.backward()
                        total_policy_loss += float(seq_loss.item())

                        del sub_ids, sub_targets, sub_tok_logps, token_loss, seq_loss, sub_mask

                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        pipeline.model.parameters(), max_norm=1.0
                    )
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step_metrics["policy_loss"] = float(total_policy_loss)
                    step_metrics["telemetry/grad_norm"] = float(
                        grad_norm.item() if hasattr(grad_norm, "item") else grad_norm
                    )
                    if distill_seq_count > 0:
                        step_metrics["r_zero_ratio"] = distill_r_zero_sum / distill_seq_count
                        step_metrics["type1_conflict_ratio"] = distill_t1_sum / distill_seq_count
                        step_metrics["type2_conflict_ratio"] = distill_t2_sum / distill_seq_count
                        mean_lr = distill_log_ratio_sum / distill_seq_count
                        step_metrics["mean_log_ratio"] = mean_lr
                        step_metrics["telemetry/mean_log_ratio"] = mean_lr

                del rewards_tensor, comp_mask, act_mask, eff_mask, group_mask, token_active_mask
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception as opt_exc:
                logger.warning("Policy optimizer step skipped or failed: %s", opt_exc)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        advantages = compute_group_normalized_rewards(rollout_rewards, group_size=num_rollouts)
        mean_reward = sum(rollout_rewards) / len(rollout_rewards) if rollout_rewards else 0.0

        telemetry["episodes_completed"] += 1
        telemetry["mean_rewards"].append(mean_reward)
        telemetry["group_advantages"].append(advantages)
        telemetry["last_step_metrics"] = step_metrics

        if wandb_run is not None:
            wandb_payload = {
                "step": step + 1,
                "mean_reward": mean_reward,
                "min_reward": min(rollout_rewards) if rollout_rewards else 0.0,
                "max_reward": max(rollout_rewards) if rollout_rewards else 0.0,
                "advantage_mean": (sum(advantages) / len(advantages) if advantages else 0.0),
            }
            wandb_payload.update(step_metrics)
            wandb.log(wandb_payload, step=step + 1)

        if (step + 1) % logging_steps == 0 or step == 0 or (step + 1) == total_steps:
            if adapter.grpo_config.distillation_enabled:
                logger.info(
                    "Step %d/%d (%.1f%%) [%s] — Mean Reward: %.4f | Policy Loss: %.4f | Filtered: %.1f%% | Effective Tokens: %d | R0: %.2f | LogRatio: %+.3f | T1 Conf: %.2f | T2 Conf: %.2f | Grad Norm: %.3f | Tool Eff: %.2f | Advantages: %s",
                    step + 1,
                    total_steps,
                    ((step + 1) / total_steps) * 100,
                    adapter.grpo_config.algorithm.upper(),
                    mean_reward,
                    step_metrics.get("policy_loss", 0.0),
                    step_metrics.get("filtered_groups_ratio", 0.0) * 100.0,
                    int(step_metrics.get("effective_tokens", 0)),
                    step_metrics.get("r_zero_ratio", 0.0),
                    step_metrics.get("mean_log_ratio", 0.0),
                    step_metrics.get("type1_conflict_ratio", 0.0),
                    step_metrics.get("type2_conflict_ratio", 0.0),
                    step_metrics.get("telemetry/grad_norm", 0.0),
                    step_metrics.get("telemetry/tool_interaction_efficiency", 1.0),
                    [round(a, 3) for a in advantages[:4]],
                )
            else:
                logger.info(
                    "Step %d/%d (%.1f%%) [%s] — Mean Reward: %.4f | Policy Loss: %.4f | Filtered: %.1f%% | Effective Tokens: %d | Advantages: %s",
                    step + 1,
                    total_steps,
                    ((step + 1) / total_steps) * 100,
                    adapter.grpo_config.algorithm.upper(),
                    mean_reward,
                    step_metrics.get("policy_loss", 0.0),
                    step_metrics.get("filtered_groups_ratio", 0.0) * 100.0,
                    int(step_metrics.get("effective_tokens", 0)),
                    [round(a, 3) for a in advantages[:4]],
                )

        if (step + 1) % save_steps == 0 or (step + 1) == total_steps:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            adapter.save_checkpoint(str(out_path))
            with open(out_path / "training_state.json", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "dry_run": False,
                        "episodes": telemetry["episodes_completed"],
                        "current_step": step + 1,
                        "total_steps": total_steps,
                        "final_mean_reward": mean_reward,
                        "reward_history": telemetry["mean_rewards"],
                        "last_step_metrics": step_metrics,
                    },
                    f,
                    indent=2,
                )
            (out_path / "rlvr_policy_config.json").write_text(
                json.dumps(
                    {
                        "adapter": "SkyRLSQLEnvironment",
                        "model_path": str(model_path),
                        "max_turns": int(training_cfg.get("max_turns", 5)),
                        "steps": step + 1,
                    },
                    indent=2,
                )
            )

            # Persist model adapter weights and tokenizer if pipeline has them loaded
            if pipeline.model is not None:
                try:
                    # Guard against serializing a duplicate 15GB base model onto disk.
                    # Only call save_pretrained if the model is a PEFT adapter or explicit full save is enabled.
                    is_peft = hasattr(pipeline.model, "peft_config") or hasattr(
                        pipeline.model, "active_adapter"
                    )
                    save_full_model = bool(training_cfg.get("save_full_model", False))
                    if is_peft or save_full_model:
                        if teacher_adapter_name is not None:
                            try:
                                pipeline.model.save_pretrained(
                                    out_path, selected_adapters=["default"]
                                )
                            except TypeError:
                                pipeline.model.save_pretrained(out_path)
                        else:
                            pipeline.model.save_pretrained(out_path)
                    else:
                        logger.info(
                            "Base model is not a PEFT adapter; preserving base checkpoint reference in rlvr_policy_config.json without duplicating 15GB weights to %s.",
                            out_path,
                        )
                except Exception as e:
                    logger.warning("Could not save model to %s: %s", out_path, e)
            elif Path(str(model_path)).is_dir():
                import shutil

                for f_name in [
                    "adapter_config.json",
                    "adapter_model.safetensors",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "vocab.json",
                    "merges.txt",
                ]:
                    src_f = Path(str(model_path)) / f_name
                    dst_f = out_path / f_name
                    if src_f.exists() and not dst_f.exists():
                        shutil.copy2(src_f, dst_f)
            if pipeline.tokenizer is not None:
                try:
                    pipeline.tokenizer.save_pretrained(out_path)
                except Exception as e:
                    logger.warning("Could not save tokenizer to %s: %s", out_path, e)

    if wandb_run is not None:
        wandb_run.finish()

    telemetry["status"] = "training_completed"
    logger.info(
        "Multi-Turn RLVR Agent Training Completed successfully. Artifacts saved to %s",
        output_dir,
    )
    return telemetry


def _normalize_cli_args() -> None:
    """Normalize CLI arguments so common training parameters work with or without 'training.' prefix.

    Uses Hydra's '++' (add-or-override) semantics to guarantee successful execution
    regardless of whether a specific config group defines that key in its static struct.
    """
    import sys

    top_level_groups = {
        "environment",
        "data",
        "model",
        "training",
        "reward",
        "evaluation",
        "project_name",
        "seed",
        "dry_run",
        "paths",
        "sweeps",
        "verification",
        "hydra",
    }

    normalized_argv = [sys.argv[0]]
    for arg in sys.argv[1:]:
        if "=" in arg and not arg.startswith(("-", "@")):
            clean_arg = arg.lstrip("+")
            key = clean_arg.split("=")[0].strip()
            root_key = key.split(".")[0].strip()
            if root_key not in top_level_groups:
                normalized_argv.append(f"++training.{clean_arg}")
                continue
            elif root_key == "training" and "." in key:
                normalized_argv.append(f"++{clean_arg}")
                continue
        normalized_argv.append(arg)
    sys.argv = normalized_argv


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Hydra CLI main entrypoint."""
    logger.info("Starting RLVR Agent training with config:\n%s", OmegaConf.to_yaml(cfg))
    run_rlvr_training(cfg)


if __name__ == "__main__":
    _normalize_cli_args()
    main()
