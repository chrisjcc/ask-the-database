---
language:
- en
license: apache-2.0
library_name: peft
pipeline_tag: text-generation
base_model:
- Qwen/Qwen2.5-Coder-7B-Instruct
datasets:
- chrisjcc/ask-the-database
tags:
- text-to-sql
- reinforcement-learning
- rlvr
- grpd
- opdvr
- harness-zero
- spider
- spider-2
- verifiable-rewards
- sqlite
- zero-budget-eval
- qwen2.5-coder
- lora
---

# AskTheDatabase: Multi-Turn Verifiable Text-to-SQL 🤖🗄️

> Autonomous relational schema exploration and natural language to SQL translation with Iterative Privileged GRPD and verifiable execution rewards.

Translating complex natural language questions into accurate SQL across unfamiliar enterprise schemas is fraught with schema hallucinations, join fanouts, and dialect drift. Instead of generating brittle queries in a single greedy step, **AskTheDatabase** operates as an interactive agent that explores schemas, samples table records, dry-runs trial queries in a secure sandbox, and self-corrects execution errors.

---

## Model Details

- **Model Name:** `chrisjcc/ask-the-database`
- **Model Variant:** `enterprise_grpd` (Enterprise Iterative Privileged GRPD (Warm-Start + Gold-Subgraph DDL over 49 Spider 2.0-DBT Schemas))
- **Base Model:** `Qwen/Qwen2.5-Coder-7B-Instruct` (PEFT LoRA adapter `r=16, alpha=32`)
- **Training Paradigm:** Multi-Turn Agentic Exploration with Verifiable Execution Rewards & Dual-Adapter Privileged Schema GRPD
- **Primary Dataset:** `chrisjcc/ask-the-database`
- **License:** Apache 2.0

---

## Key Capabilities & Interactive Tools

The model is trained to interleave reasoning thoughts with procedural tool calls (`<tool>...</tool>` / `<final_answer>...</final_answer>`, with legacy command aliases):
1. `inspect_schema` (`\schema [table_name]`): Inspect exact DDL schemas, primary keys, and foreign key relations.
2. `sample_data` (`\sample [table_name] [column_name]`): Inspect distinct categorical values to prevent value hallucination.
3. `execute_sql` (`\sql [query]`): Execute trial queries against an in-process SQLite sandbox to inspect execution plans and catch runtime errors before final commitment.

---

## Empirical Benchmark & Decision Gate Results

### 1. Benchmark Execution Accuracy
| Benchmark | Samples | Test-Suite Acc (TS) | Execution Acc (EX) | Valid Exec Rate (VA) | Recovery Rate (MRR) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Spider 1.0 Dev** | 1034 | **`70.02%`** | **`73.69%`** | **`95.55%`** | `1.10%` | `98.37%` of 14B GRPO reference (`71.18%`) |
| **Spider 2.0-SQLite** | 135 | `2.96%` | `2.96%` | **`68.89%`** | `0.00%` | Zero-forgetting enterprise adaptation (`+4.45 pp` vs. `64.44%` zero-shot baseline) |

#### Training Provenance & Progression (`Qwen/Qwen2.5-Coder-7B-Instruct`, PEFT LoRA `r=16`)
- **C0 Harness-Zero SFT Baseline**: `47.10% TS / 49.71% EX / 68.67% VA`
- **C1 Pure RLVR (GRPO)**: `68.47% TS / 72.92% EX / 94.68% VA`
- **C6-Iter-R2 (Phase 5B Iterative Privileged GRPD)**: `70.02% TS / 73.89% EX / 95.16% VA` (`98.37%` 14B parity; `64.44% VA` Spider 2.0-SQLite)
- **Enterprise GRPD (`enterprise_grpd`)**: Warm-started from `c6_iter_r2_grpd` (`lr=5e-6`, `40%` Spider 1.0 anchor mix, `300` steps) with a frozen dual-adapter `c6_iter_r2_grpd` Gold-Subgraph Oracle DDL teacher over **605** mutation-verified Spider 2.0-DBT tasks (`47/49` schemas, `85.79%` unique AST templates, `89.75%` complex enterprise SQL) → **`70.02% TS / 95.55% VA` Spider 1.0 Dev** & **`68.89% VA` Spider 2.0-SQLite**.


### 2. Pre-Registered Zero-Budget MVE Decision Gates (Live Cluster Telemetry)
The model was verified against the project's pre-registered Zero-Budget Evaluation Harness decision gates:
- **Gate 1 (Latency Budget):** 0.1268 s (126.80 ms) across 5 passes (target: ≤ 3.0 s) → **PASSED**
- **Gate 2 (Rank Correlation):** Spearman ρ = 1.0000 vs. Spider Dev (target: ρ ≥ 0.88) → **PASSED**
- **Gate 3 (Diagnostic Resolution):** 100.0% attribution, 100.0% hallucination reduction (10 → 0 misses) → **PASSED**
- **Gate 4 (Mutation Sensitivity):** 100.0% bug detection rate, 0.0% escape rate across dual fixtures → **PASSED**

**Official Verdict:** `MVE ADJUDICATION DECISION: GO`

---

## Quickstart & Inference Usage

### Using the High-Level Pipeline
```python
from ask_the_database.inference.pipeline import NL2SQLPipeline

pipeline = NL2SQLPipeline(
    model_path="chrisjcc/ask-the-database",
    max_turns=5,
)

trajectory = pipeline.run_interactive(
    question="How many singers are from France?",
    db_path="data/databases/concert_singer/concert_singer.sqlite",
    db_id="concert_singer",
)
print(f"Generated SQL: {trajectory.final_query}")
print(f"Valid Execution: {trajectory.final_execution_success}")
```

### Direct PEFT / Transformers Usage
```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_model_id = "Qwen/Qwen2.5-Coder-7B-Instruct"
tokenizer = AutoTokenizer.from_pretrained("chrisjcc/ask-the-database")
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    torch_dtype="auto",
    device_map="auto",
)
model = PeftModel.from_pretrained(base_model, "chrisjcc/ask-the-database")

prompt = "<|im_start|>user\nDatabase: concert_singer\nQuestion: What is the highest stadium capacity?<|im_end|>\n<|im_start|>assistant\n"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=512)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

---

## Intended Use & Safety Sandbox
- **Target Use:** Translating complex business and analytical natural language questions into accurate, executable SQLite queries.
- **Sandboxing Guardrails:** All candidate queries run inside an isolated read-only SQLite sandbox with query execution timeouts (< 2.0 s), AST write-protection, and query plan inspection (`EXPLAIN QUERY PLAN`) to flag and reject unconstrained Cartesian joins (`SCAN TABLE ... WITHOUT INDEX`).
