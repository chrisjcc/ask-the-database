# Step-by-Step Guide: End-to-End Training & Evaluation Pipeline

This operational guide provides end-to-end instructions for running the complete `AskTheDatabase` training, distillation, reinforcement learning, and evaluation pipeline on remote compute servers or HPC GPU clusters using `make` commands.

> [!NOTE]
> **Research & Experimental Findings:**  
> - For the Harness-Zero procedural distillation track and MVE reports, refer to [`docs/research/harness-zero/mve_final_report.md`](research/harness-zero/mve_final_report.md) and [`docs/research/harness-zero/feasibility_study.md`](research/harness-zero/feasibility_study.md).
> - For OPDVR and GRPD policy distillation with verifiable reward gating (`make train-grpd` vs `make train-rlvr`), refer to the dedicated [`docs/opdvr_training_guide.md`](opdvr_training_guide.md) and [`docs/research/opdvr/README.md`](research/opdvr/README.md).
> - **Enterprise Schema Caveat (100+ Tables / 1,000+ Columns)**: Single-pass text-to-SQL models are insufficient on large enterprise schemas due to context dilution, opaque cell values, and undocumented business logic. Before deploying on enterprise data warehouses, review [`docs/enterprise_deployment_caveats.md`](enterprise_deployment_caveats.md) for the required agentic pipeline components (schema linking, data probing, semantic layer / RAG, and execution-guided self-correction).

```
                      End-to-End Operational Pipeline Architecture
   ┌─────────────────┐       ┌────────────────────────────────────────────────────────┐
   │ 0. Server Setup │ ───>  │ 1. Data Preprocessing (Spider Schemas & Splits)        │
   └─────────────────┘       └───────────────────────────┬────────────────────────────┘
                                                         │
                                                         ▼
   ┌──────────────────────────────────────────────────────────────────────────────────┐
   │ 2. Supervised Fine-Tuning & Distillation                                         │
   │    • 2.1 Conventional SFT Warmup (`make train-sft`)                              │
   │    • 2.2 Harness-Zero Trajectory Distillation (`make collect-distillation` / SFT)│
   └─────────────────────────────────────┬────────────────────────────────────────────┘
                                         │
                                         ▼
   ┌──────────────────────────────────────────────────────────────────────────────────┐
   │ 3. Multi-Turn RLVR Agent Training (SkyRL / GRPO in `SkyRLSQLEnvironment`)        │
   │    • 3.1 Fast Dry-Run Smoke Test (`make train-grpo ARGS="dry_run=true"`)         │
   │    • 3.2 Single-Node Policy Training (`make train-grpo`)                         │
   │    • 3.3 Multi-GPU Cluster Sweeps (`sbatch scripts/slurm/launch_rlvr_sweep.sh`)  │
   └─────────────────────────────────────┬────────────────────────────────────────────┘
                                         │
                                         ▼
   ┌──────────────────────────────────────────────────────────────────────────────────┐
   │ 4. Benchmark Evaluation & Telemetry                                              │
   │    • 4.1 Benchmark Evaluation (`make evaluate`)                                  │
   │    • 4.2 Sample Efficiency & Accuracy Comparison (`make compare-rlvr`)           │
   │    • 4.3 Weights & Biases Live Telemetry                                         │
   └─────────────────────────────────────┬────────────────────────────────────────────┘
                                         │
                                         ▼
   ┌──────────────────────────────────────────────────────────────────────────────────┐
   │ 5. Local Serving & Interactive UI (`streamlit run app/streamlit_app.py`)         │
   └──────────────────────────────────────────────────────────────────────────────────┘
```

---

## 0. Initial Remote Server Setup

Clone the repository and configure an isolated Python 3.11 virtual environment:

```bash
# 1. Clone repository
git clone https://github.com/chrisjcc/ask-the-database.git
cd ask-the-database

# 2. Create and activate a Python 3.11 virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# 3. Install AskTheDatabase in editable mode with development, training, and tracking dependencies (including wandb)
make install

# HPC Cluster Best Practice: Prevent user ~/.local site-packages from leaking into environment
export PYTHONNOUSERSITE=1

# Optional (GPU Cluster): If you need a specific CUDA build of PyTorch matching your NVIDIA drivers:
# pip install torch --index-url https://download.pytorch.org/whl/cu121

# 4. Verify test suite and type safety
make lint
make test
```

### Configure Credentials (`.env`)
Copy the environment template and populate your API credentials:
```bash
cp .env.template .env
```
Populate the required keys in `.env`:
```bash
# Hugging Face token for downloading base models and Spider datasets
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx

# Hugging Face Cache Directory (Essential on HPC clusters to avoid filling ~/.cache / home quota)
HF_HOME=/data/dust/user/clseitz/.cache/huggingface

# Google AI Studio key for free Gemini 2.0 Flash teacher review (0 token costs)
GEMINI_API_KEY=AIzaxxxxxxxxxxxxxxxxxxxx

# Weights & Biases for live training telemetry and trajectory logging
WANDB_API_KEY=xxxxxxxxxxxxxxxxxxxx
WANDB_PROJECT=ask-the-database
```

---

## 1. Data Acquisition & Preprocessing

### 1.1 Spider 1.0 Benchmark Preprocessing

Download the SQLite database archives, extract the Spider training and validation splits, and build verified JSONL dataset splits:

```bash
make preprocess
```
* **Artifacts Generated:**
  - `data/databases/*.sqlite` (Extracted SQLite database files)
  - `data/processed/train.jsonl` (Normalized training split, 6,997 instances)
  - `data/processed/val.jsonl` (Held-out validation split, 1,034 instances)

---

### 1.2 Spider 2.0-DBT Enterprise Asset Pipeline (DuckDB to SQLite Conversion)

Spider 2.0-DBT evaluates text-to-SQL agents across complex enterprise analytics environments (e.g., Salesforce, Stripe, Shopify, GitHub modeled via dbt). The source assets are distributed as DuckDB database files (`.duckdb` / `.ddb`). The `DuckDBToSQLiteConverter` pipeline ports these assets into hermetic SQLite databases with automated schema definition translation, complex type handling (`TIMESTAMPTZ`, `DECIMAL`, JSON, `UUID`), and 100% row-count parity verification.

#### Asset Acquisition & Directory Placement
Download the DuckDB assets from the official Spider 2.0 repository ([xlang-ai/Spider2](https://github.com/xlang-ai/Spider2)) or Hugging Face dataset mirrors (`harborframework/harbor-datasets` / `xlangai/spider2-lite`), and place the unzipped files into:
```
data/raw/spider2_dbt/
```

#### Batch Conversion Target
Execute the streaming DuckDB-to-SQLite conversion and parity validation:
```bash
make convert-spider2-dbt ARGS="--source-dir data/raw/spider2_dbt --target-dir data/databases/spider2_dbt --report-file results/spider2_dbt_conversion_summary.json"
```
* **Parameters:**
  - `--source-dir`: Path containing source DuckDB databases (scans recursively for `.duckdb` and `.ddb` files).
  - `--target-dir`: Destination directory where converted SQLite databases are stored under `data/databases/spider2_dbt/`, preserving the nested task directory structure to avoid name collisions across tasks sharing file names (e.g., `solution/gold.sqlite` vs `tests/gold.sqlite`).
  - `--report-file`: JSON report documenting per-database latency, table schemas, and table-level row-count parity verification.
  - `--batch-size`: Batch streaming chunk size (default: 2000 rows).
  - `--limit`: Optional integer to limit the number of databases converted (useful for dry runs).

#### Automated Pipeline Verification
Run the unit test suite verifying type mapping, hermetic `TIMESTAMPTZ` casting, and directory isolation:
```bash
make test-spider2-dbt
```
* This tests synthetic DuckDB databases containing complex data types (dates, timestamps, decimals, JSON, strings, NULLs), converts them to SQLite in memory, and verifies 100% row-count and schema parity.

#### Zero-Budget Smoke Evaluation Gate
Verify that core evaluation gates and mutation tests pass with sub-30ms latency:
```bash
make smoke-eval
```

---

## 2. Supervised Fine-Tuning & Distillation

### 2.1 Conventional SFT Baseline Training (Condition 2)

Train the base model on ground-truth static text-to-SQL demonstration pairs using LoRA ($r=16, \alpha=32$):

```bash
# Standard Makefile invocation (Condition 2: Conventional Baseline):
make train-sft ARGS="model=qwen2_5_coder_1_5b training.dataset_path=data/processed/train.jsonl training.output_dir=models/mve/sft_baseline training.num_train_epochs=2 training.per_device_train_batch_size=4 training.gradient_accumulation_steps=2 training.learning_rate=2e-5"

# (Direct CLI equivalent for Slurm scripts):
# python3 scripts/train_sft.py model=qwen2_5_coder_1_5b training.dataset_path=data/processed/train.jsonl training.output_dir=models/mve/sft_baseline training.num_train_epochs=2 training.per_device_train_batch_size=4 training.gradient_accumulation_steps=2 training.learning_rate=2e-5
```
* **Resulting Checkpoint:** `models/mve/sft_baseline` (or custom `training.output_dir`)
* **Data Format:** `data/processed/train.jsonl` consists of single-turn demonstration pairs where the user prompt contains the question and full database schema DDL, and the assistant responds directly with the target SQL.
* **LoRA & Rank-Stabilized LoRA (rsLoRA) Support:**
  - **Standard LoRA (default):** Scales adapter updates by $s = \alpha / r$.
    ```bash
    make train-sft ARGS="training.lora.use_rslora=false training.lora.r=16 training.lora.lora_alpha=32"
    ```
  - **Rank-Stabilized LoRA (rsLoRA):** Scales adapter updates by $s = \alpha / \sqrt{r}$ to stabilize learning dynamics as rank increases ($r \ge 16, 32, 64$).
    ```bash
    make train-sft ARGS="training.lora.use_rslora=true training.lora.r=32 training.lora.lora_alpha=64"
    ```
  - **Full Fine-Tuning (LoRA Disabled):**
    ```bash
    make train-sft ARGS="training.lora.enabled=false training.learning_rate=1e-5"
    ```
  - For comprehensive architecture and scaling details, see [LoRA & rsLoRA SFT Guide](file:///Users/christiancontrerascampana/Desktop/GitHub/text-to-sql/ask-the-database/docs/lora_rslora_sft_guide.md).

---

### 2.2 Harness-Zero Procedural Trajectory Distillation (Condition 4)

Fine-tune the student policy on on-policy multi-turn rollouts reviewed and repaired by the reference review harness $\mathcal{K}_{\text{SQL}}$ to internalize schema inspection and error recovery behaviors:

> [!TIP]
> **Why run dry runs first?**  
> Dry runs are fast smoke tests designed to catch configuration, environment, database path, and syntax errors without allocating long-running GPU compute:
> 1. `make collect-distillation ARGS="--dry-run"` verifies SQLite paths, reference rules, and JSONL export.
> 2. `make train-harness-zero ARGS="dry_run=true"` verifies tokenizer loading, LoRA configuration, and optimizer allocation.

#### Step 1: Collect Reviewed Trajectories
Collect balanced, difficulty-stratified teacher-reviewed trajectories (150 medium, 200 hard, 150 extra-hard):

```bash
# Standard Makefile invocation (Full 500-sample balanced stratification):
make collect-distillation ARGS="--raw-spider data/raw/spider_data/train_spider.json --databases-dir data/databases --n-medium 150 --n-hard 200 --n-extra 150 --output data/distillation/reviewed_trajectories.jsonl --metrics-output data/distillation/collection_metrics.json"

# Fast dry-run smoke test (5 sample episodes to verify pipeline health):
make collect-distillation ARGS="--dry-run"
```

* **Teacher Backend Options:**
  - **Deterministic Pure Rule Engine (Default — 100% Offline, Zero API Calls):**
    ```bash
    make collect-distillation ARGS="--teacher-backend rule"
    ```
  - **Optional: Google Gemini 2.0 Flash (External LLM Teacher via `GEMINI_API_KEY`):**
    ```bash
    make collect-distillation ARGS="--teacher-backend litellm --teacher-model gemini/gemini-2.0-flash"
    ```

* **Student Policy Options:**
  - **Offline Mock Policy (`MockStudentPolicy`, Default):**
    Uses a simulation student that reproduces realistic exploration failures (premature query emission, unsampled categoricals), allowing $\mathcal{K}_{\text{SQL}}$ to intercept and record canonical 4–9 turn repaired trajectories at **zero GPU compute and zero API token cost**.
    ```bash
    make collect-distillation ARGS="--student-backend mock"
    ```
  - **Online Student Policy (`LiteLLMStudentPolicy`):**
    Uses a live neural language model (e.g., `Qwen/Qwen2.5-Coder-7B-Instruct` or Ollama/vLLM) that executes interactive rollouts in the database environment; whenever the student commits procedural violations or exploratory mistakes, $\mathcal{K}_{\text{SQL}}$ dynamically intercepts and repairs the actions in real time, recording genuine on-policy trajectories.

---

#### How the Online Loop Works Step-by-Step

In the online mode, a live neural model actively interacts with the database environment while the reference harness ($\mathcal{K}_{\text{SQL}}$) acts as an active procedural guardrail:

```
                    Online Harness-Zero Distillation Loop
                    
   User Question Prompt (x)
             │
             ▼
   Student LLM (e.g. Qwen2.5-Coder)
             │
             ├── Emits raw completion: e.g. <final_answer>SELECT * FROM accounts</final_answer>
             ▼
   [Harness Reviewer: K_SQL]
             │
             ├── Intercepts proposal before database execution
             ├── Evaluates: Has the student inspected 'accounts'? ──► NO!
             ├── Issues: decision='REPLACE'
             └── Injects: <tool name="inspect_schema">["accounts"]</tool>
             ▼
   [Database Sandbox (SkyRLSQLEnvironment)]
             │
             ├── Executes inspect_schema(["accounts"])
             └── Returns schema DDL observation o_1
             ▼
   Student LLM Turn 2
             │
             ├── Receives observation o_1 in its conversational context
             ├── Emits next action based on real schema
             └── ...
```

1. **Step 1: Student Proposal**: The live student LLM inspects the question and dialogue history, autoregressively generating its proposed next action (e.g. attempting SQL execution or final answer).
2. **Step 2: Real-Time Interception**: Before the action reaches the database, $\mathcal{K}_{\text{SQL}}$ evaluates the proposal against the 4 procedural invariants without oracle gold query leakage.
3. **Step 3: Corrective Replacement**: If an invariant is violated (e.g. uninspected table), $\mathcal{K}_{\text{SQL}}$ overrides the proposal with the required exploratory tool call (`inspect_schema` or `sample_data`).
4. **Step 4: Sandbox State Transition**: The environment executes the verified tool action and returns real database feedback (DDL, row samples, or error traces).
5. **Step 5: Interactive Rollout Progression**: The student continues to the next turn with updated observations until reaching verified final answer submission.

---

#### How to Run the Online Version via CLI

Execute trajectory collection with `--student-backend litellm` and select your student model (local vLLM, Ollama, or hosted API):

```bash
# Standard Makefile invocation (Online collection via LiteLLM / Ollama):
make collect-distillation ARGS="--student-backend litellm --student-model ollama/qwen2.5-coder:7b --teacher-backend rule --output data/distillation/reviewed_trajectories_online.jsonl"

# Direct CLI equivalent with local vLLM / OpenAI-compatible endpoint:
python3 scripts/collect_reviewed_trajectories.py \
  --student-backend litellm \
  --student-model "openai/Qwen/Qwen2.5-Coder-7B-Instruct" \
  --teacher-backend rule \
  --output data/distillation/reviewed_trajectories_online.jsonl \
  --metrics-output data/distillation/collection_metrics_online.json
```

---

#### Comparison: Offline Mock vs. Online Real Model

| Feature | Offline Mock Policy (`MockStudentPolicy`) | Online Student Policy (`LiteLLMStudentPolicy`) |
| :--- | :--- | :--- |
| **Default Setting** | **Yes (`--student-backend mock`)** | No (`--student-backend litellm`) |
| **Model In-the-Loop** | Deterministic Python simulator | Live LLM (e.g. `Qwen/Qwen2.5-Coder-7B-Instruct`) |
| **Compute / Token Cost** | **Zero GPU compute, 0 API tokens** | Requires GPU compute or LLM API calls |
| **Execution Latency** | Sub-minute generation for 500 trajectories | Bound by sequential LLM generation latency |
| **Trajectory Realism** | Follows canonical 4-turn structural progression | Captures model's idiosyncratic reasoning and errors |
| **Distributional Fit** | Clean demonstration data for warm-start | Strict on-policy distribution matching model weights |

> [!NOTE]
> **On-Policy Literature Rationale (Ye et al., arXiv:2609.24974):**  
> In the literature, the online version is used when you want the distilled training set to be **strictly on-policy** to the student's exact failure distribution before fine-tuning. The offline mock version provides the identical structural schema-inspection habits at **zero computational cost**.

#### Step 2: Fine-Tune on Reviewed Trajectories

```bash
# Standard Makefile invocation (Condition 4: Harness-Zero Distillation):
make train-harness-zero ARGS="model=qwen2_5_coder_1_5b training.output_dir=models/mve/harness_zero training.num_train_epochs=2 training.per_device_train_batch_size=2 training.gradient_accumulation_steps=4 training.learning_rate=2e-4 training.max_seq_length=2048"

# (Direct CLI equivalent for Slurm scripts):
# python3 scripts/train_sft.py model=qwen2_5_coder_1_5b training.dataset_path=data/distillation/reviewed_trajectories.jsonl training.output_dir=models/mve/harness_zero training.num_train_epochs=2 training.per_device_train_batch_size=2 training.gradient_accumulation_steps=4 training.learning_rate=2e-4 training.max_seq_length=2048
```
* **Resulting Checkpoint:** `models/mve/harness_zero`

> [!IMPORTANT]
> **Multi-Turn Trajectory Preservation (`load_sft_dataset`):**  
> `data/distillation/reviewed_trajectories.jsonl` stores the full 4–9 turn interactive conversation (`inspect_schema`, `execute_sql`, `final_answer`) inside `item["messages"]`. The training dataset loader [`src/ask_the_database/training/dataset.py`](../src/ask_the_database/training/dataset.py) preserves these multi-turn message sequences verbatim. This ensures the student policy learns active schema exploration and test query execution before emitting final SQL answers, bypassing the need for pre-computed schema DDL in the initial user prompt.

---

## 3. Multi-Turn Reinforcement Learning (RLVR / GRPO)

Train agent policies in `SkyRLSQLEnvironment` using Group Relative Policy Optimization (GRPO) with multi-turn verifiable rewards (test-suite correctness, execution accuracy, AST validity, and error recovery bonus).

### 3.1 Fast Dry-Run Smoke Test
Always verify environment initialization, rollout buffering, and reward computation before launching long training jobs:
```bash
make train-grpo ARGS="dry_run=true"
```

### 3.2 Single-Node Policy Training
Train the agent policy starting from either an SFT baseline or the Harness-Zero distilled checkpoint:

```bash
# Train starting from Harness-Zero checkpoint (Recommended for fast convergence):
make train-grpo ARGS="training.model_path=models/sft/harness_zero training.output_dir=models/rlvr/harness_zero_grpo training.max_steps=200"

# Train starting from Conventional SFT baseline:
make train-grpo ARGS="training.model_path=models/sft/checkpoint-final training.output_dir=models/rlvr/baseline_grpo training.max_steps=200"
```
* **Resulting Checkpoint:** `models/rlvr/.../training_state.json` and policy adapter weights.

### 3.3 Scaling to Cluster Infrastructure: Distributed Slurm Sweeps
To scale multi-turn GRPO across HPC GPU clusters (such as DESY Maxwell):
```bash
sbatch scripts/slurm/launch_rlvr_sweep.sh
```

---

## 4. Benchmark Evaluation & Telemetry

### 4.1 Benchmark Evaluation on Held-Out Splits
Evaluate checkpoints across standard Spider splits and robustness variants (`spider_dev`, `spider_realistic`). Note the evaluation protocol differences between interactive agent policies and conventional single-turn baselines:

#### A. Interactive Multi-Turn Evaluation (Harness-Zero & RLVR Policies)
Evaluated with `max_turns=5` to permit interactive schema inspection, row sampling, syntax verification, and error recovery:

```bash
# Standard Makefile invocation (Condition 4: Harness-Zero):
make evaluate ARGS="evaluation.model_path=models/mve/harness_zero 'evaluation.benchmarks=[spider_dev]' evaluation.max_turns=5 evaluation.output_dir=results/harness_zero_full_eval evaluation.summary_file=results/harness_zero_full_eval/summary.json"

# Standard Makefile invocation (Condition 5: RLVR Policy):
make evaluate ARGS="evaluation.model_path=models/rlvr/final 'evaluation.benchmarks=[spider_dev]' evaluation.max_turns=5 evaluation.output_dir=results/rlvr_eval evaluation.summary_file=results/rlvr_eval/summary.json"
```

#### B. Conventional Single-Turn Evaluation (SFT Baseline)
Evaluated with `max_turns=1`, matching standard single-turn text-to-SQL benchmark protocols:

```bash
# Standard Makefile invocation (Condition 2: Conventional SFT Baseline):
make evaluate ARGS="evaluation.model_path=models/mve/sft_baseline 'evaluation.benchmarks=[spider_dev]' evaluation.max_turns=1 evaluation.output_dir=results/baseline_full_eval evaluation.summary_file=results/baseline_full_eval/summary.json"
```

### 4.2 Compare RLVR Sample Efficiency & Asymptotic Accuracy
Quantify convergence speed, cumulative reward AUC, and held-out test-suite gains between two comparative training runs:

```bash
make compare-rlvr
```
*(Or specify explicit paths: `python3 scripts/compare_rlvr_efficiency.py --run-a-dir models/rlvr/baseline_grpo --run-b-dir models/rlvr/harness_zero_grpo`)*

* **Outputs Generated:**
  - `results/rlvr_sample_efficiency_report.md`
  - `results/rlvr_sample_efficiency_summary.json`

### 4.3 Weights & Biases (W&B) Dashboard Inspection
Weights & Biases telemetry is **enabled by default** across all Hydra training configurations (`sft.yaml`, `grpo_single_turn.yaml`, `rlvr_skyrl_agent.yaml`). Monitor live telemetry under project `ask-the-database`:

> [!TIP]
> **Offline Toggle:** If running on an offline compute node or without W&B credentials, disable tracking by passing `training.report_to=none` or `training.wandb.enabled=false`.

1. **`mean_reward` vs. `step` (Convergence Speed Curve)**:
   - Tracks the progression of mean rollout reward. Harness-Zero initialized runs cross positive reward ($R > 0$) early (bypassing the zero-variance cold-start plateau).
2. **`advantage_mean` vs. `step` (Gradient Learning Signal)**:
   - Confirms non-zero, healthy GRPO gradient updates without advantage collapse.
3. **`min_reward` & `max_reward` vs. `step` (Rollout Envelope)**:
   - Highlights group diversity among the $G=4$ parallel rollouts per prompt.

---

## 5. Interactive Querying & Local Serving

Launch the Streamlit web application to inspect database schemas, ask natural language questions, and trace multi-turn query execution in real time:

```bash
streamlit run app/streamlit_app.py
```

---

## 6. Hugging Face Release & Card Generation

The repository provides automated tooling to generate and publish Model Cards (`MODEL_README.md`) and Dataset Cards (`DATASET_README.md`) incorporating Spider benchmark metrics and Zero-Budget MVE decision gate results.

### 6.1 Local Offline Inspection (`make generate-hf-cards`)
```bash
make generate-hf-cards
```
- **Invokes:** `python3 scripts/release_to_hf.py --card-only`
- **Output:** Writes markdown cards locally to `results/cards/DATASET_README.md` and `results/cards/MODEL_README.md`.
- **Purpose:** Allows offline review and verification of metadata, benchmark tables, and tool usage examples before publishing to remote repositories.

### 6.2 Remote Hub Publication (`make publish-hf-cards`)
Deploy the generated cards directly to Hugging Face Hub:
- **Model Card:** [https://huggingface.co/chrisjcc/ask-the-database](https://huggingface.co/chrisjcc/ask-the-database)
- **Dataset Card:** [https://huggingface.co/datasets/chrisjcc/ask-the-database](https://huggingface.co/datasets/chrisjcc/ask-the-database)

```bash
# Publish via make with target repositories
make publish-hf-cards ARGS="--model-repo chrisjcc/ask-the-database --dataset-repo chrisjcc/ask-the-database"

# Or directly via Python CLI
python3 scripts/release_to_hf.py --publish-cards \
  --model-repo chrisjcc/ask-the-database \
  --dataset-repo chrisjcc/ask-the-database
```
*Note: Requires `HF_TOKEN` with write permissions in your environment or `.env` file.*

For full details and CLI flag references, see [`docs/huggingface_card_generation_guide.md`](huggingface_card_generation_guide.md).

---

## 7. Summary of Operational Makefile Commands

| Command | Action | Output / Checkpoint |
| :--- | :--- | :--- |
| `make install` | Installs dependencies in editable mode | Virtualenv configured |
| `make lint` | Runs Ruff linter and strict Mypy type-check | Zero warnings |
| `make test` | Executes full Pytest unit test suite | 171/171 tests passing |
| `make smoke-eval` | Runs fast in-process zero-budget smoke check (< 3.0s) | Sub-second regression check |
| `make evaluate-zero-budget-mve` | Adjudicates 4-gate Zero-Budget MVE decision gates | `results/zero_budget_mve_summary.json` |
| `make setup-hooks` | Installs native local git pre-commit hook (< 0.2s) | `.git/hooks/pre-commit` |
| `make generate-hf-cards` | Generates local Hugging Face README cards | `results/cards/*.md` |
| `make publish-hf-cards` | Publishes README cards to Hugging Face Hub | Remote Hub repositories |
| `make preprocess` | Downloads and tokenizes Spider datasets | `data/processed/train.jsonl` |
| `make train-sft` | Trains Conventional SFT Baseline | `models/sft/checkpoint-final` |
| `make collect-distillation` | Collects K_SQL reviewed trajectories | `data/distillation/reviewed_trajectories.jsonl` |
| `make train-harness-zero` | Trains SFT on Harness-Zero trajectories | `models/sft/harness_zero` |
| `make train-grpo` | Runs multi-turn GRPO / RLVR training | `models/rlvr/final` |
| `make evaluate` | Evaluates models on Spider test suites | `results/evaluation_summary.json` |
| `make compare-rlvr` | Compares RLVR sample efficiency & accuracy | `results/rlvr_sample_efficiency_report.md` |
| `make evaluate-mve` | Adjudicates Decision Gates (`GO`/`NO-GO`) | `docs/research/harness-zero/mve_final_report.md` |

