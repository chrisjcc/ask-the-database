---
license: apache-2.0
language:
- en
task_categories:
- text-generation
tags:
- text-to-sql
- sql
- sqlite
- spider
- spider-2
- dbt
- rlvr
- grpd
configs:
- config_name: enterprise_synthesized
  default: true
  data_files:
  - split: train
    path: enterprise_synthesized.jsonl
- config_name: spider
  data_files:
  - split: train
    path: train.jsonl
  - split: validation
    path: val.jsonl
- config_name: spider2_sqlite
  data_files:
  - split: validation
    path: spider2_sqlite.jsonl
---

# AskTheDatabase Trajectories, Enterprise Synthesis & Evaluation Benchmark 🗄️

> Mutation-verified enterprise Text-to-SQL synthesis tasks and relational benchmark datasets for **AskTheDatabase**.

This dataset repository powers the training and empirical evaluation of **AskTheDatabase**, enabling 7B coding models to move beyond brittle single-turn SQL generation toward verifiable, multi-turn schema exploration and Iterative Privileged GRPD over complex enterprise schemas.

---

## Configurations & Subsets

### 1. `enterprise_synthesized` (Default — SQL-Zero Enterprise DBT Corpus, 605 Tasks)
Autonomously synthesized over **47 / 49** unlabeled **Spider 2.0-DBT** enterprise SQLite databases using a protocol-aligned neural Challenger (`c6_iter_r2_grpd`) grounded with compact sample rows, **verify-before-deduplicate** masked-AST template gating, **bounded-slice in-memory Mutation Equivalence (`R_TS`)**, and **Gold-Subgraph DDL extraction** (`<= 2,500` tokens):

| Gate M1 Sub-Metric | Observed | M1 Threshold | Status |
| :--- | :---: | :---: | :---: |
| **Admitted Tasks** | **`605`** | `>= 500` | **PASS** |
| **Neural / Catalog Mix** | **`553` neural (`91.4%`) / `52` catalog (`8.6%`)** | Hybrid (Neural-Primary) | **PASS** |
| **Databases Covered** | **`47 / 49`** | `>= 25` | **PASS** |
| **Global Template Uniqueness** | **`85.79%`** (`519 / 605`) | `>= 70.0%` | **PASS** |
| **Complex Enterprise Queries** | **`89.75%`** (`543 / 605`) | `>= 30.0%` | **PASS** |
| **Gold-Subgraph DDL `<= 2,500` Tokens** | **`100.0%`** (`605 / 605`) | `100.0%` | **PASS** |

```python
from datasets import load_dataset

dataset = load_dataset("chrisjcc/ask-the-database", "enterprise_synthesized")
print(dataset["train"][0]["question"], dataset["train"][0]["gold_sql"])
```

### 2. `spider` (Normalized Spider 1.0 Relational Benchmark)
Normalized Spider 1.0 text-to-SQL benchmark train (`train.jsonl`, 7,000 samples) and dev (`val.jsonl`, 1,034 samples) splits with aligned SQLite database paths.

```python
dataset = load_dataset("chrisjcc/ask-the-database", "spider")
```

### 3. `spider2_sqlite` (Spider 2.0-Lite Local SQLite Evaluation Split)
Prepared 135-task enterprise SQLite evaluation split (`spider2_sqlite.jsonl`) spanning multi-table real-world databases (`E_commerce`, `Baseball`, `Airlines`, `California_Traffic_Collision`, etc.).

```python
dataset = load_dataset("chrisjcc/ask-the-database", "spider2_sqlite")
```

### Auxiliary Training Pipeline Formats (Local Generation)
In addition to the three hosted Hub splits above, the `AskTheDatabase` repository includes local scripts to generate intermediate SFT/RLVR artifacts:
- `reviewed_trajectories`: Multi-turn exploration trajectories curated and verified by `K_SQL` procedural rules (`inspect_schema`, `sample_data`, `execute_sql`).
- `filtered_rollouts`: Student rollout trajectories filtered by execution accuracy and mutation test-suite rewards.

---

## Schema & Features

- `db_id` *(string)*: Unique identifier of the target SQLite database.
- `question` *(string)*: User natural language inquiry.
- `gold_sql` *(string)*: Ground-truth reference SQL query.
- `gold_tables` *(list of strings)*: Physical tables referenced by `gold_sql` (excluding CTE aliases) for compact Gold-Subgraph DDL privileged distillation.
- `masked_template` *(string)*: Canonical `sqlglot` AST template with literals/identifiers masked for repetition gating.
- `is_complex_enterprise` *(bool)*: Indicates multi-table `JOIN`, `CTE`, window function, or subquery structure.
- `mutation_verified` *(bool)*: Whether the SQL passes bounded-slice mutation equivalence verification (`R_TS`).

---

## Licensing & Attribution
- Spider 1.0 & Spider 2.0-DBT source schemas: [Yale LILY Lab / XLANG Lab](https://yale-lily.github.io/spider) (CC BY-SA 4.0).
- Synthesized enterprise tasks, curated trajectories & fixtures: Apache 2.0.
