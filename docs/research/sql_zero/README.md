# SQL-Zero Research & Feasibility Track

This directory contains the independent research documentation, feasibility analysis, and comparative assessment for **SQL-Zero: Self-Evolving Text-to-SQL** ([arXiv:2609.04697](https://arxiv.org/abs/2609.04697), September 2026) within the `AskTheDatabase` ecosystem.

---

## Documents in this Track

1. 📄 **[SQL-Zero Feasibility Study (v2.0.0 — Post-OPDVR / Phase 5B Refresh)](feasibility_study_sql_zero.md)**:
   - Comprehensive theoretical and empirical analysis of SQL-Zero's zero-annotation proposer–solver self-play spiral.
   - Deconstruction of the Challenger reward mechanics: format integrity gate ($f$), difficulty gating function ($d(k)$ peaking at $k=1$ of $n=5$), and masked-SQL-template repetition penalty ($\rho = \lambda |c| / |B|$).
   - In-depth investigation of empirical scaling dynamics and systemic failure modes:
     - The **7B Transfer Erosion** phenomenon (in-domain BIRD gains accompanied by $-2.5\,\text{pp}$ collapse on Spider test transfer).
     - **Policy Entropy Decay** ($0.34 \to 0.06$) and token length shrinkage under un-reset alternating GRPO.
     - **Diversity Exhaustion** and candidate yield collapse under fixed proposal budgets.
     - The **Reasoning Trace Ablation** showing $\langle\text{think}\rangle$ tokens provide no net accuracy gain at $2.4\times$ token cost.
   - Comparative 8-dimensional architectural matrix contrasting **SQL-Zero**, **HarnessSQL**, and **AskTheDatabase** (updated with **Iterative Privileged GRPD** `70.02% TS / 98.37%` 14B parity and Spider 2.0-SQLite zero-shot `64.44% VA / 2.96% EX`).
   - Updated v2.0.0 strategic blueprint for adapting SQL-Zero's Challenger (seeded from protocol-aligned `c6_iter_r2_grpd`) over the **49 unlabeled Spider 2.0-DBT databases**, paired with **bounded-slice Mutation Equivalence ($\mathcal{R}_{\text{TS}}$)**, **Gold-Subgraph DDL extraction**, and **Iterative Privileged GRPD (`C6-Iter`)**.
   - Phased 4-stage implementation roadmap.

2. 🧪 **[SQL-Zero Enterprise MVE Acceptance Specification & Live Results](../../experiments/sql_zero_enterprise_mve.md)**:
   - Pre-registered Go/No-Go acceptance criteria (**Gates M1–M5**) and **live DESY empirical results** for `epic/sql-zero-enterprise-synthesis` (Epic [#118](https://github.com/chrisjcc/ask-the-database/issues/118), PR [#123](https://github.com/chrisjcc/ask-the-database/pull/123)).
   - **Live MVE Outcome (`ITERATE`, 4/5 Gates PASSED)**:
     - **M1 (`PASS`)**: `605` mutation-verified tasks (`91.4%` neural Challenger) across `47/49` DBT DBs, `85.79%` global template uniqueness, `89.75%` complex enterprise SQL, `100.0%` Gold-Subgraph DDL `<= 2,500` tokens.
     - **M2 (`ITERATE`)**: Spider 2.0-SQLite VA lifted `+4.45 pp` (`64.44% -> 68.89%`, R1 `71.85%`; VA `PASS`), while EX remained capped at `2.96%` (`4/135`) across all three 7B checkpoints due to isolated Spider 2.0 harness ceilings (tracked in follow-up Issue [#128](https://github.com/chrisjcc/ask-the-database/issues/128)).
     - **M3 (`PASS`)**: Warm-Start Enterprise GRPD (`c6_iter_r2_grpd` init, `lr=5e-6`, `40%` anchor mix) retained exact **`70.02%` Spider 1.0 Dev TS** (`+0.00 pp`), hit a new project high **`95.55%` VA** (`+0.39 pp`), and lifted MRR to **`1.10%`**.
     - **M4 & M5 (`PASS`)**: `35/35` golden smoke gate in `69 ms`, `380/380` unit/integration tests passing.
   - Operational Make targets: `make synthesize-enterprise-tasks`, `make train-enterprise-grpd`, `make evaluate-sql-zero-mve`.

---

## High-Level Verdict Summary

| Framework | Core Alignment Paradigm | Enterprise Schemas (>20 tables) | Test-Time Verification | Spurious Match Protection | Empirical Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **SQL-Zero** | Zero-Annotation Proposer–Solver Self-Play | ❌ Incompatible (Monolithic DDL) | ❌ None (Greedy single-pass) | ❌ Low (Single DB state) | +6.6 to +7.3 on BIRD; plateaus after It 1; collapses on 7B transfer |
| **HarnessSQL** | Teacher Rejection SFT + Distributed RL | ✅ Supported (DSH-SQL POMDP) | ❌ None (Greedy single-pass) | ❌ Low (Single DB state) | SOTA on Spider 2.0-SQLite; high compute & teacher cost |
| **AskTheDatabase** | Harness-Zero + Iterative Privileged GRPD (`C6-Iter` & Enterprise GRPD) | ✅ Supported (Tool Registry POMDP + Gold-Subgraph DDL) | ✅ Continuous Logit Tournaments | ✅ Absolute (Bounded-Slice Mutation $\mathcal{R}_{\text{TS}}$) | **70.02% TS / 73.69% EX / 95.55% VA** on Spider 1.0 (zero forgetting); **`68.89%–71.85% VA / 2.96% EX`** Spider 2.0-SQLite (`605` verified DBT tasks); ~69 ms micro-harness |

**Recommendation (v2.0.0)**: **Selectively adapt SQL-Zero's Adversarial Challenger difficulty gating (`d(k)` peaking at `k=1`) and masked-template deduplication—seeded from protocol-aligned `c6_iter_r2_grpd` (`64.44% VA` on Spider 2.0)—to autonomously synthesize enterprise tasks over the 49 unlabeled Spider 2.0-DBT databases, then train via Iterative Privileged GRPD (`C6-Iter`) with Gold-Subgraph DDL extraction and bounded-slice Mutation Equivalence ($\mathcal{R}_{\text{TS}}$).**
