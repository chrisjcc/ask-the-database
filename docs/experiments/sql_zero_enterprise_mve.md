# Minimal Viable Experiment (MVE): SQL-Zero Enterprise Task Synthesis & Iterative Privileged GRPD

**Status**: Proposed & Pre-Registered (Go/No-Go Acceptance Specification for Merging Epic PR into `main`)  
**Date**: December 20, 2026  
**Parent Epic Issue**: [#118](https://github.com/chrisjcc/ask-the-database/issues/118)  
**Parent Epic Branch**: `epic/sql-zero-enterprise-synthesis`  
**Parent Blueprint**: [SQL-Zero Feasibility Study v2.0.0](../research/sql_zero/feasibility_study_sql_zero.md)  
**Baseline Checkpoints**:
- **Spider 1.0 Dev Winner (Phase 5B Track A Round 2)**: `models/rlvr/c6_iter_r2_grpd` (`70.02% TS / 73.89% EX / 95.16% VA`, `98.37%` 14B scale parity)
- **Spider 2.0-SQLite Zero-Shot Baseline ($N = 135$)**: `models/rlvr/c6_iter_r2_grpd` (`2.96% EX / 2.96% TS / 64.44% VA`, 4× EX and 4.6× VA above earlier `0.74% EX / 14.07% VA` GSPO baseline)

---

## 1. Scientific Motivation & Experimental Hypothesis

Phase 5B proved that **Iterative Privileged Self-Distillation (`C6-Iter-R2`)** on a single 7B GPU breaks `70% TS` on Spider 1.0 (`70.02% TS / 95.16% VA`) and transfers strong interactive execution validity (`64.44% VA`, `87 / 135` valid enterprise SQL executions) zero-shot onto **Spider 2.0-SQLite** (`20–80+` table enterprise schemas). However, exact execution accuracy remains at **`2.96% EX`** (`4 / 135`) due to the **Enterprise Schema Annotation Void**: zero labeled training tasks exist for our 49 converted Spider 2.0-DBT databases (`data/databases/spider2_dbt/`).

**Core MVE Hypothesis**:
> Adapting SQL-Zero's **Adversarial Challenger mechanics** (Difficulty Gate $d(k)$ peaking at $k=1$ + Masked-SQL-Template Deduplication $\rho = \lambda |c|/|B|$) seeded from our **protocol-aligned `c6_iter_r2_grpd` (`64.44% VA`)** over the 49 unlabeled Spider 2.0-DBT databases—and training via **Iterative Privileged GRPD (`C6-Iter`) with Gold-Subgraph DDL extraction and Spider 1.0 curriculum mixing**—will at least **double Spider 2.0-SQLite execution accuracy (`2.96%` $\to$ `>= 6.0% EX`)** while **eliminating SQL-Zero's `-2.5 pp` 7B transfer erosion on Spider 1.0 Dev (`>= 68.50% TS`)**.

---

## 2. Controlled Experimental Design

| Dimension | Control Baseline (`c6_iter_r2_grpd`) | Treatment (`enterprise_grpd`) |
| :--- | :--- | :--- |
| **Student Initialization (`default`)** | `models/sft/c0_harness_zero` (`47.10% TS`) | `models/sft/c0_harness_zero` (`47.10% TS`, fresh student reset) |
| **Frozen Privileged Teacher (`teacher_sft`)** | `models/rlvr/c6_iter_grpd` (`69.54% TS`) | **`models/rlvr/c6_iter_r2_grpd`** (`70.02% TS`, `64.44% VA` on Spider 2.0) |
| **Training Corpus** | Spider 1.0 `train.jsonl` (105 DBs shuffled) | **Synthesized Spider 2.0-DBT corpus + Spider 1.0 anchor mix** (shuffled across all DBs) |
| **Privileged Teacher DDL Context** | Full database DDL (`<= 2,500` tokens) | **Gold-Subgraph DDL** (tables referenced in `s_gold` via `sqlglot` AST, `<= 2,500` tokens) |
| **RL Objective & Hyperparameters** | `grpd`, `gating=relu`, `w=0.2`, `clip=2.0`, `min_std=0.15`, `lr=1e-5`, `250` steps | Identical (`configs/training/enterprise_grpd.yaml`) |
| **Verification Safeguard** | Full SQLite mutation suite (`R_TS`) | **Bounded-Slice In-Memory Mutation (`R_TS`, $\le 2{,}000$ rows/table)** on admitted enterprise tasks |

---

## 3. Pre-Registered MVE Acceptance Criteria (Go / No-Go Gates for Merge to `main`)

Integration of `epic/sql-zero-enterprise-synthesis` into `main` requires **all five pre-registered decision gates (M1–M5)** to **PASS** simultaneously (adjudicated programmatically via `make evaluate-sql-zero-mve`):

| Gate ID | Dimension | Quantitative Acceptance Criterion | Baseline Reference | Adjudication Method |
| :---: | :--- | :--- | :--- | :--- |
| **M1** | **Enterprise Synthesis Yield, Diversity & DDL Fit** | $\ge 500$ admitted tasks across $\ge 25 / 49$ DBT DBs; masked-template uniqueness $\ge 0.70$; $\ge 30\%$ multi-table `JOIN` / `CTE` / window queries; `100%` gold-subgraph DDL $\le 2{,}500$ tokens | `0` labeled Spider 2.0-DBT tasks | `results/enterprise_synthesis_summary.json` (`scripts/synthesize_enterprise_tasks.py`) |
| **M2** | **Spider 2.0-SQLite Enterprise Lift ($N = 135$)** | **`EX >= 6.0%`** ($\ge 2\times$ baseline, $\ge 8 / 135$ solved) **AND** **`VA >= 65.0%`** | `2.96% EX` (`4 / 135`), `64.44% VA` (`c6_iter_r2_grpd`) | `make evaluate-spider2` $\to$ `results/eval_spider2_enterprise_grpd.json` |
| **M3** | **Zero Catastrophic Forgetting on Spider 1.0 Dev ($N = 1{,}034$)** | **`TS >= 68.50%`** ($\le 1.52\,\text{pp}$ drift from `70.02%`, staying $\ge$ Pure RLVR `C1 = 68.47%`) | `70.02% TS` (`c6_iter_r2_grpd`), `68.47% TS` (`C1`) | `make evaluate` $\to$ `results/eval_spider1_enterprise_grpd.json` |
| **M4** | **Sub-Second Golden Regression Gate** | **`35 / 35` (100.0%)** golden cases pass in `< 3.0s` (`~24 ms` nominal) | `35 / 35` (`18.9 ms`) | `make smoke-eval` (`ZeroBudgetHarness`) |
| **M5** | **Engineering & Verification Integrity** | All 4 phase sub-PRs merged into `epic/sql-zero-enterprise-synthesis`; `ruff`, `mypy`, and full offline `pytest` pass with 0 errors | `363` passing tests | CI & local verification suite |

### Decision Rule
- **GO (Merge Epic PR to `main`)**: Gates **M1–M5 all PASS**. Enterprise task synthesis + Iterative Privileged GRPD is empirically validated as a net improvement on Spider 2.0-SQLite with zero Spider 1.0 regression.
- **ITERATE (Keep on Epic Branch)**: If **M1, M4, M5 PASS** but **M2 or M3 FAILS**, diagnose via synthesis difficulty mix (`k=1` yield), anchor curriculum ratio (`anchor_mix_ratio`), or step budget before merging.
- **NO-GO (Archive as Research Finding)**: If enterprise synthesis degrades both `VA` (`< 60%`) and Spider 1.0 `TS` (`< 66%`) despite curriculum mixing, document the failure mode and close without merging into `main`.

---

## 4. End-to-End DESY Execution Runbook

```bash
# Step 0: Switch to the Epic branch on DESY
git fetch origin
git checkout -B epic/sql-zero-enterprise-synthesis origin/epic/sql-zero-enterprise-synthesis

# Step 1 (Gate M1): Synthesize verified enterprise tasks over the 49 Spider 2.0-DBT SQLite DBs
export CUDA_VISIBLE_DEVICES=1
make synthesize-enterprise-tasks 2>&1 | tee synthesize_enterprise_tasks.log

# Step 2 (Phase 3 Training): Train Enterprise Iterative Privileged GRPD (7B, ~2h single GPU)
make train-enterprise-grpd 2>&1 | tee train_enterprise_grpd.log

# Step 3 (Gate M2): Evaluate on Spider 2.0-SQLite (N = 135 enterprise tasks)
make evaluate-spider2 ARGS="evaluation.model_path=models/rlvr/enterprise_grpd evaluation.summary_file=results/eval_spider2_enterprise_grpd.json"

# Step 4 (Gate M3): Evaluate retention on Spider 1.0 Dev (N = 1,034 academic anchor)
make evaluate ARGS="evaluation.model_path=models/rlvr/enterprise_grpd evaluation.summary_file=results/eval_spider1_enterprise_grpd.json"

# Step 5 (Gates M1–M5): Adjudicate all MVE Go/No-Go decision gates
make evaluate-sql-zero-mve
```
