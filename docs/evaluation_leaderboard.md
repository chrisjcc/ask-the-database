# AskTheDatabase: Live Empirical Evaluation Leaderboard & Ablation Report

**Last Updated**: December 21, 2026 (`v2.0.0`)  
**Backbone**: `Qwen/Qwen2.5-Coder-7B-Instruct` (`bfloat16`, PEFT LoRA `r=16, alpha=32, dropout=0.05`)  
**Promoted Production Checkpoint**: [`chrisjcc/ask-the-database`](https://huggingface.co/chrisjcc/ask-the-database) (`models/rlvr/enterprise_grpd`)  
**Published Dataset Repository**: [`chrisjcc/ask-the-database`](https://huggingface.co/datasets/chrisjcc/ask-the-database) (`enterprise_synthesized`, `spider`, `spider2_sqlite`)

---

## 1. Executive Summary

This leaderboard aggregates **100% live neural inference evaluations** executed on NVIDIA RTX A6000 GPUs across three progressive research milestones for **AskTheDatabase**:
1. **Phase 5A (7-Condition Shuffled OPDVR / GRPD Study)** — establishes the multi-turn RLVR (`C1`) baseline (`68.47%` TS), validates sign-aligned ReLU gating polarity (`C5` negative control = `46.81%` TS), proves Privileged Oracle DDL transfer (`C6 > C4` by `+4.64 pp` TS), and uncovers Weak-Teacher ReLU Asymmetry ($\pi_T \ll \pi_\theta$).
2. **Phase 5B (4-Teacher Privileged Schema Ablation & Live 14B Reference)** — isolates XML tool-protocol alignment from teacher scale (`+7.35 pp` TS for a zero-RL 7B SFT teacher vs. unaligned external `14B`, widening to `+15.86 pp` combined with iterative RL), validates **Iterative Privileged Self-Distillation (`C6-Iter-R2`)** at **`70.02%` TS / `73.89%` EX / `95.16%` VA**, and clears **live H4 parity** against **both** the empirically measured matched-budget 14B Pure GRPO baseline (`66.05%` TS → **`106.01%`** parity, **`+3.97 pp`**) and the stricter pre-registered `71.18%` target (**`98.37%`** — **live H1–H4 `PASSED`**).
3. **SQL-Zero Enterprise Task Synthesis & Warm-Start Enterprise GRPD** — synthesizes **`605`** mutation-verified enterprise tasks across **`47 / 49`** unlabeled Spider 2.0-DBT databases (Gate M1 **PASSED**) and trains **`enterprise_grpd`**, preserving **exact `70.02%` Spider 1.0 Dev TS** (zero forgetting), hitting an all-time high **`95.55%` Spider 1.0 VA** (`1.10%` MRR), and lifting **Spider 2.0-SQLite VA by `+4.45 pp`** (`64.44%` $\to$ **`68.89%`**).

---

## 2. Spider 1.0 Dev Master Leaderboard ($N = 1{,}034$, 20 Unseen Databases)

All models were evaluated with `max_turns = 5` using live multi-turn SQLite sandbox interaction (`inspect_schema`, `sample_data`, `execute_sql`) and full mutation Test-Suite Accuracy (`TS`).

### 2.1 Phase 5A: 7-Condition Shuffled Study (Frozen 7B `C0` SFT Teacher)

| Condition | Model / Post-Training Regime | Test-Suite Acc (`TS`) | Execution Acc (`EX`) | Valid SQL Rate (`VA`) | Recovery (`MRR`) | $\Delta$ `TS` vs. `C0` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **C0** | Harness-Zero SFT Baseline (`c0_harness_zero`) | `47.10%` | `49.71%` | `68.67%` | `0.38%` | — |
| **C1** | Pure RLVR — GRPO (`c1_pure_grpo`) | **`68.47%`** | **`72.92%`** | **`94.68%`** | `0.00%` | **`+21.37 pp`** |
| **C2** | Vanilla OPD + GRPO (`c2_vanilla_opd`, `gating=none`) | `63.93%` | `67.70%` | `90.33%` | `0.60%` | `+16.83 pp` |
| **C3** | Binary OPDVR (`c3_binary_opdvr`, binary $R \in \{-1,+1\}$) | `58.41%` | `62.86%` | `84.14%` | `0.00%` | `+11.31 pp` |
| **C4** | Full GRPD (`c4_grpd`, `gating=relu`, no Oracle DDL) | `56.87%` | `60.74%` | `80.08%` | `0.00%` | `+9.77 pp` |
| **C5** | Inverted GRPD (`c5_inv_grpd`, `gating=inverse` control) | `46.81%` | `50.39%` | `69.63%` | `0.19%` | `-0.29 pp` |
| **C6** | Privileged Schema GRPD (`c6_priv_grpd`, 7B `C0` + Oracle DDL) | `61.51%` | `65.57%` | `83.66%` | **`1.40%`** | `+14.41 pp` |

### 2.2 Phase 5B & Enterprise Specialization: Privileged Teacher & Production Leaderboard

| Checkpoint | Teacher / Curriculum Regime | Test-Suite Acc (`TS`) | Execution Acc (`EX`) | Valid SQL Rate (`VA`) | Recovery (`MRR`) | Live 14B Parity (`66.05%`) | Pre-Reg Ref (`71.18%`) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `c6_14b_grpd` | External `Qwen2.5-Coder-14B-Instruct` (unaligned) + Oracle DDL | `54.16%` | `57.45%` | `71.95%` | `3.86%` | `82.00%` | `76.09%` | Phase 5B Track B (Unaligned) |
| `c6_priv_grpd` | Frozen 7B `C0` SFT (`47.10%`) + Oracle DDL | `61.51%` | `65.57%` | `83.66%` | `1.40%` | `93.13%` | `86.41%` | Phase 5A C6 |
| `c1_pure_grpo_14b` | Live 14B Pure GRPO *(matched 30 SFT + 250 GRPO budget)* | `66.05%` | `70.60%` | `92.65%` | `2.96%` | `100.00%` | `92.79%` | **Live 14B Reference** |
| `c6_14b_aligned_grpd_v2` | External `14B` + `c1_pure_grpo_14b` (`66.05%`) + Oracle DDL *(dual-GPU bf16)* | `66.63%` | `70.41%` | `93.52%` | **`4.58%`** *(All-time high)* | **`100.88%`** | `93.61%` | Track B Aligned *(Live H4 PASS, +12.47 pp vs. unaligned)* |
| `c6_iter_grpd` | Frozen 7B `C1` RL (`68.47%`) + Oracle DDL (Track A R1) | `69.54%` | `73.21%` | `94.58%` | `0.36%` | **`105.28%`** | `97.70%` | Phase 5B R1 *(Live H4 PASS)* |
| `c6_iter_r2_grpd` | Frozen 7B `R1` (`69.54%`) + Oracle DDL (Track A R2) | **`70.02%`** | **`73.89%`** | `95.16%` | `0.00%` | **`106.01%`** | **`98.37%`** | **Phase 5B H1–H4 PASS (Both)** |
| **`enterprise_grpd`** *(Promoted)* | Warm-start `c6_iter_r2_grpd` + Frozen Gold-Subgraph DDL (`605` DBT tasks + `40%` Spider 1.0 anchors) | **`70.02%`** | `73.69%` | **`95.55%`** *(All-time high)* | **`1.10%`** | **`106.01%`** | **`98.37%`** | **HF Production (`v2.0.0`)** |

### 2.3 Live Matched-Budget 7B vs. 14B Scaling & RLVR Recovery (`C0 → C1`)

Both backbones were trained under the **exact same budget**: `30` steps of Harness-Zero SFT on `150` reviewed traces (`lr = 2e-5`, LoRA `r = 16, alpha = 32`, eff. batch `16`), followed by `250` shuffled steps of Pure GRPO (`lr = 1e-5`, `G = 4`, `max_turns = 5`, `seed = 42`):

| Backbone | `C0` SFT (`30` steps) | `C1` Pure GRPO (`250` steps) | RLVR Gain (`C0 → C1`) | `VA` Gain (`C0 → C1`) | `C1` Recovery (`MRR`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **7B** (`Qwen2.5-Coder-7B-Instruct`) | `47.10%` TS / `49.71%` EX / `68.67%` VA (`0.38%` MRR) | `68.47%` TS / `72.92%` EX / `94.68%` VA | **`+21.37 pp` TS** | `+26.01 pp` | `0.00%` |
| **14B** (`Qwen2.5-Coder-14B-Instruct`) | **`19.83%` TS / `21.47%` EX / `32.30%` VA (`0.25%` MRR)** | **`66.05%` TS / `70.60%` EX / `92.65%` VA** | **`+46.22 pp` TS** | **`+60.35 pp`** | **`2.96%`** |

> [!NOTE]
> **Matched-Budget Empirical Caveat & Pre-Registered `71.18%` Target**: Both `71.18%` (`MODEL_14B_GRPO_ACC`, preserved as our pre-registered Phase 5 feasibility target) and **`66.05%`** (`MODEL_14B_GRPO_LIVE_ACC`, live `c1_pure_grpo_14b`) are reported side-by-side for full transparency. Under the identical `30`-step SFT warmup, 14B started **`-27.27 pp` TS (`-36.37 pp` VA) behind** 7B—and yet `250` steps of Pure GRPO delivered more than `2×` 7B's RLVR gain (`+46.22 pp` TS, `+60.35 pp` VA, `2.96%` MRR). A 14B run given a longer SFT/RL budget may continue climbing toward `~71%`. Against the live matched-budget 14B baseline (`≥ 98.0%` = `≥ 64.73%` TS), **R1 (`105.28%`)**, **R2 (`106.01%`)**, and **7B C1 (`103.66%`)** all pass decisively; we retain **R2 (`c6_iter_r2_grpd`, `70.02%`)** over R1 (`69.54%`) despite diminishing returns (`+0.48 pp` TS, `+5` queries) because it is monotonically stronger on `TS`/`EX`/`VA` at zero extra inference cost, warm-started `enterprise_grpd`, and uniquely clears **both** the live (`106.01%`) and pre-registered (`98.37%`) gates.

---

## 3. Enterprise Transfer Leaderboard: Spider 2.0-SQLite ($N = 135$)

Evaluated under `max_turns = 5` across 135 real-world multi-table SQLite enterprise analytics tasks (`E_commerce`, `Baseball`, `Airlines`, `California_Traffic_Collision`, etc.).

| Model / Checkpoint | Benchmark Split | Total Samples | Test-Suite Acc (`TS`) | Execution Acc (`EX`) | Valid SQL Rate (`VA`) | Recovery (`MRR`) | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Earlier GSPO Baseline | `spider2_sqlite` | `135` | `0.74%` | `0.74%` | `14.07%` | `0.00%` | Pre-GRPD baseline |
| `c6_iter_r2_grpd` | `spider2_sqlite` | `135` | `2.96%` | `2.96%` | `64.44%` | `0.00%` | Zero-shot (`4.0×` EX, `4.6×` VA vs. GSPO) |
| **`enterprise_grpd`** *(Promoted)* | `spider2_sqlite` | `135` | `2.96%` | `2.96%` | **`68.89%`** | `0.00%` | **`+4.45 pp` VA lift** (Gate M2 VA PASS) |

> [!NOTE]
> **Diagnosed Spider 2.0-SQLite Evaluation Harness Ceiling (Issue [#128](https://github.com/chrisjcc/ask-the-database/issues/128))**: Forensic inspection of valid-but-mismatched predictions (`93 / 135` valid executions vs. `4 / 135` exact CSV matches) isolated three evaluation-harness constraints rather than synthesis/training regressions: (1) missing `external_knowledge` markdown file contents in `src/ask_the_database/data/spider2/preprocessor.py`, (2) strict exact-tuple/column-order CSV grading in `ExecutionEquivalenceEvaluator` vs. Spider 2.0's official flexible vector matcher, and (3) short `max_turns = 5` budget on 30–100 table enterprise schemas. Re-adjudicating `c6_iter_r2_grpd` vs. `enterprise_grpd` after upgrading these three harness components is tracked in Issue [#128](https://github.com/chrisjcc/ask-the-database/issues/128).
>
> **Enterprise Deployment Caveat**: Even frontier models drop from `~85%+` on small schemas to under `20%–35%` in a single pass on Spider 2.0–scale enterprise warehouses due to context dilution, opaque cell values, and undocumented business logic. See [`docs/enterprise_deployment_caveats.md`](enterprise_deployment_caveats.md) for the four required production agentic components (dynamic schema linking, data probing, semantic layer / RAG, and execution-guided self-correction) and how AskTheDatabase maps to each.

---

## 4. Automated Quality & Regression Gates

### 4.1 SQL-Zero Enterprise Synthesis Gate M1 Scorecard (`results/enterprise_synthesis_summary.json`)

| Sub-Metric | Observed | M1 Threshold | Status |
| :--- | :---: | :---: | :---: |
| **Admitted Verified Tasks** | **`605`** | `≥ 500` | **PASS** |
| **Neural / Catalog Mix** | **`553` neural (`91.4%`) / `52` catalog (`8.6%`)** | Hybrid (Neural-Primary) | **PASS** |
| **Databases Covered** | **`47 / 49`** | `≥ 25` | **PASS** |
| **Global Template Uniqueness** | **`85.79%`** (`519 / 605`) | `≥ 70.0%` | **PASS** |
| **Complex Enterprise Queries** | **`89.75%`** (`543 / 605`) | `≥ 30.0%` | **PASS** |
| **Gold-Subgraph DDL `≤ 2,500` Tokens** | **`100.0%`** (`605 / 605`) | `100.0%` | **PASS** |

### 4.2 Zero-Budget Golden Regression Gate (`make smoke-eval`)

| Gate Criterion | Observed | Threshold | Status |
| :--- | :---: | :---: | :---: |
| **Golden Sanity Pass Rate** | **`35 / 35` (`100.0%`)** | `100.0%` | **PASS** |
| **End-to-End Execution Latency** | **`23–69 ms`** (`0.02–0.07 s`) | `< 3.0 s` | **PASS** |
| **Diagnostic Trap Attribution** | **`100.0%`** (0 false escapes across dual fixtures) | `100.0%` | **PASS** |

---

## 5. Key Empirical Findings & References

1. **Protocol Alignment & Teacher Capability Strictly Dominate Raw Scale ($\rho = 1.000$)**: Aligning the exact same frozen `14B` teacher (`c1_pure_grpo_14b` LoRA adapter, dual-GPU `bf16`) catapulted the 7B student by **`+12.47 pp` TS** (`54.16% → 66.63%`), **`+12.96 pp` EX** (`57.45% → 70.41%`), **`+21.57 pp` VA** (`71.95% → 93.52%`), and an all-time high **`4.58%` MRR**—surpassing its own 2× larger 14B teacher (`66.05%`) by `+0.58 pp` TS (`100.88%` live H4 parity). Across all four protocol-aligned teachers (`47.10% → 66.05% → 68.47% → 69.54%`), student TS rises strictly monotonically (`61.51% → 66.63% → 69.54% → 70.02%`), beating its own privileged teacher in every single case.
2. **Iterative Privileged Self-Distillation Clears 14B Scale Parity on 1× 7B GPU**: Upgrading the frozen shared-base teacher monotonically lifted Spider 1.0 Dev TS from `61.51%` (`C0` teacher) $\to$ `69.54%` (`C1` teacher) $\to$ **`70.02%`** (`R1` teacher), achieving **`106.01%`** of the live matched-budget 14B Pure GRPO baseline (`66.05%` TS, **`+3.97 pp`**) and **`98.37%`** of the stricter pre-registered `71.18%` reference with only `~100 MB` dual-adapter overhead.
3. **Zero-Forgetting Enterprise Adaptation via Warm-Start Gold-Subgraph GRPD**: Initializing from `c6_iter_r2_grpd` (`lr = 5e-6`, `40%` Spider 1.0 anchor mix, `300` steps) with a frozen dual-adapter Gold-Subgraph DDL teacher over `605` verified DBT tasks retained exact **`70.02%` Spider 1.0 TS**, raised Spider 1.0 VA to a new high of **`95.55%`** (`1.10%` MRR), and lifted Spider 2.0-SQLite VA by **`+4.45 pp`** (`64.44%` $\to$ **`68.89%`**).

### Detailed Reports
- Enterprise Schema Caveats & External Benchmark Landscape (Spider 1.0, BIRD-SQL, Spider 2.0-Lite, BIRD-Interact): [`docs/enterprise_deployment_caveats.md`](enterprise_deployment_caveats.md#5-external-benchmark-landscape--evaluation-roadmap)
- Phase 5A & 5B OPDVR / GRPD Empirical Analysis: [`docs/research/opdvr/empirical_results.md`](research/opdvr/empirical_results.md)
- SQL-Zero Enterprise Synthesis & MVE Adjudication: [`docs/experiments/sql_zero_enterprise_mve.md`](experiments/sql_zero_enterprise_mve.md)
- Follow-Up Spider 2.0 Evaluation Harness Upgrade: [Issue #128](https://github.com/chrisjcc/ask-the-database/issues/128)
