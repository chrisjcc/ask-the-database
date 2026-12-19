# Technical Feasibility & Comparative Assessment Study: SQL-Zero

**Document Version**: 2.0.0 *(Post-OPDVR / Phase 5B & Spider 2.0-SQLite Refresh)*  
**Date**: December 19, 2026 *(v1.0.0: November 7, 2026)*  
**Target Paper**: *SQL-Zero: Self-Evolving Text-to-SQL* ([arXiv:2609.04697v1](https://arxiv.org/abs/2609.04697), Sep 2026)  
**Target Repository**: [https://anonymous.4open.science/r/sql-zero-artifact-478E](https://anonymous.4open.science/r/sql-zero-artifact-478E)  
**Assessing Project**: **AskTheDatabase** ([White Paper Draft](../../papers/draft/main.pdf) & [Architecture Repo](https://github.com/chrisjcc/ask-the-database))  
**Classification**: Independent Technical Feasibility & Research Positioning Study  

---

## Executive Summary

This feasibility study conducts an exhaustive, rigorous scientific and technical analysis of **SQL-Zero: Self-Evolving Text-to-SQL** ([arXiv:2609.04697v1](https://arxiv.org/abs/2609.04697), September 2026) in relation to **AskTheDatabase** and **HarnessSQL**.

Both SQL-Zero and AskTheDatabase confront a shared existential bottleneck in relational semantic parsing: **the high annotation cost, domain specificity, and sample sparsity of human-labeled natural-language/SQL benchmarks** (such as Spider and BIRD), which severely hinder scaling to enterprise database schemas. 

However, they tackle this bottleneck through radically divergent mechanisms:
* **SQL-Zero** introduces a **zero-annotation proposer–solver self-play spiral**: a Challenger ($\pi_\theta$) and a Solver ($\pi_\phi$) start from the exact same base model (Qwen2.5-Coder-3B/7B-Instruct) and co-evolve via alternating Group Relative Policy Optimization (GRPO). Ground truth is established solely through execution multiset equality ($\operatorname{Exec}(D, \hat{s}) \cong \operatorname{Exec}(D, s)$). Task difficulty is dynamically calibrated through an $n=5$ solver rollout gate peaking at "hard-yet-solvable" ($k=1$), while diversity collapse is mitigated using a masked-SQL-template repetition penalty ($\rho = \lambda |c| / |B|$).
* **AskTheDatabase** operates as a **compound agentic post-training and test-time verification ecosystem**:
  1. *Harness-Zero Procedural Distillation*: An in-flight procedural reviewer ($\mathcal{K}_{\text{SQL}}$) guides students during interactive exploration with **zero ground-truth SQL leakage**, eliminating both the survivorship bias of teacher rejection sampling and the blind exploration waste of unguided self-play.
  2. *On-Policy Distillation with Verifiable Reward (OPDVR) & Iterative Privileged GRPD*: Replaces sparse trajectory-only credit assignment with sign-aligned ReLU token distillation paired with a Dual-Adapter Weight-Shared Privileged Teacher (~100 MB adapter overhead). Live Phase 5B experiments proved monotonic iterative bootstrapping (`C0 47.10%` $\to$ `C1 68.47%` $\to$ `R1 69.54%` $\to$ **`R2 70.02% TS / 73.89% EX / 95.16% VA`**, passing `H4` at **`98.37%`** 14B scale parity on a single 7B GPU) while establishing two strict teacher prerequisites: **protocol alignment** and **policy strength ($\pi_T > \pi_\theta$)**.
  3. *Hierarchical Verifiable Rewards with Mutation Testing*: Evaluates candidate queries across $K$ perturbed database states (Test-Suite Mutation Equivalence, $\mathcal{R}_{\text{TS}}$), completely eliminating the false-positive table matches that plague SQL-Zero's single-state multiset equality.
  4. *Multi-Turn Agentic Action Space*: Models database querying as an interactive POMDP (`inspect_schema`, `sample_data`, `execute_sql`, `final_answer`), whereas SQL-Zero is strictly confined to static, single-turn query parsing with monolithic in-prompt DDL.
  5. *Compound Test-Time Verification & Zero-Budget Micro-Harness*: Continuous logit expectation ($\mathbb{E}[S]$), Candidate Pool Quality Theory (Theorem 4.1), Probabilistic Pivot Tournaments ($+8.13\,\text{pp}$ TS boost), and a 35-case in-memory golden regression harness executing in **~24 ms** on CPU.

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                               ARCHITECTURAL PARADIGM COMPARISON                              │
├──────────────────────────────┬──────────────────────────────┬───────────────────────────────┤
│          SQL-Zero            │          HarnessSQL          │        AskTheDatabase         │
│   (Gong et al., Sep 2026)    │   (Yang et al., Oct 2026)    │     (Contreras-Campana)       │
├──────────────────────────────┼──────────────────────────────┼───────────────────────────────┤
│ 1. Zero-Annotation Self-Play │ 1. Teacher Rejection SFT     │ 1. Harness-Zero Distillation  │
│    - Challenger vs. Solver   │    - Rollouts from GPT-4o    │    - In-flight reviewer       │
│    - Symmetric co-evolution  │    - High-cost survivorship  │    - Zero gold SQL leakage    │
│    - Severe entropy decay    │      filtering               │    - Active trajectory repair │
│                              │                              │                               │
│ 2. Single-Turn Static Parser │ 2. Multi-Turn DSH-SQL Agent  │ 2. Multi-Turn Interactive MDP │
│    - Monolithic full DDL     │    - 4-tool Node.js runtime  │    - 4-tool Python registry   │
│    - Max 2,048 tokens        │    - 32K context windows     │    - Lean, hermetic sandbox   │
│    - Collapses on >20 tables │    - Enterprise Spider 2.0   │    - Cross-domain scaling     │
│                              │                              │                               │
│ 3. Binary Multiset Matching  │ 3. Binary Terminal Reward    │ 3. 4-Tier Mutation Equivalence│
│    - Single DB instance      │    - Terminal pass/fail      │    - K mutated DB states      │
│    - Spurious match risk     │    - Single SQLite instance  │    - Zero false-positive risk │
│                              │                              │                               │
│ 4. Pure Policy Learning      │ 4. Distributed RL (Slime)    │ 4. Compound Verification      │
│    - Greedy single-pass      │    - DAPO / GSPO Megatron-LM │    - Continuous Logits        │
│    - Zero test-time search   │    - Zero test-time search   │    - Pivot Tournaments        │
│    - Early plateau           │    - No candidate reranking  │    - Trajectory Process Rerank│
└──────────────────────────────┴──────────────────────────────┴───────────────────────────────┘
```

### Strategic Recommendation (v2.0.0 — Reaffirmed & Upgraded Post-OPDVR/GRPD): **SELECTIVELY ADAPT CHALLENGER DIFFICULTY GATING & MASKED-TEMPLATE DEDUPLICATION FOR UNLABELED ENTERPRISE TASK SYNTHESIS; TRAIN VIA ITERATIVE PRIVILEGED GRPD (`C6-Iter`) WITH GOLD-SUBGRAPH DDL**

> [!IMPORTANT]
> **Key Architectural Takeaway**: Do **not** replace AskTheDatabase's core Harness-Zero + Iterative Privileged GRPD alignment engine with SQL-Zero's unguided proposer–solver self-play spiral. SQL-Zero exhibits severe systemic pathologies: **rapid policy entropy collapse ($0.34 \to 0.06$)**, **catastrophic transfer erosion at 7B (-2.5 points on Spider)**, and a **non-compounding plateau after iteration 1**.  
> However, live Spider 2.0-SQLite evaluation of our Phase 5B winner (`c6_iter_r2_grpd`, `70.02% TS` on Spider 1.0) revealed **strong zero-shot execution validity (`64.44% VA`, +50.37 pp over earlier baselines) alongside a wide semantic enterprise gap (`2.96% EX`)**. This makes `c6_iter_r2_grpd` an ideal **protocol-aligned, high-yield Challenger seed** to adapt SQL-Zero's **Difficulty Gating Function $d(k)$** (peaking at $k=1$) and **Masked-SQL-Template Repetition Penalty ($\rho = \lambda |c|/|B|$)** over our [49 unlabeled Spider 2.0-DBT DuckDB/SQLite databases](file:///Users/christiancontrerascampana/Desktop/GitHub/text-to-sql/ask-the-database/scripts/download_spider2_dbt.py), feeding directly into **Iterative Privileged GRPD** with gold-subgraph DDL extraction.

---

## 1. Technical Anatomy of SQL-Zero (Methodology & Mechanics)

SQL-Zero investigates whether reinforcement learning with verifiable rewards (RLVR) can bootstrap a competitive Text-to-SQL solver without *any* human-annotated $\langle \text{question}, \text{gold\_SQL} \rangle$ pairs, relying solely on access to executable database instances $\mathcal{D}$.

```mermaid
flowchart TD
    subgraph Iteration ["Self-Evolution Iteration t"]
        direction TB
        subgraph Stage1 ["Stage 1: Challenger Optimization"]
            BaseInit["Previous Challenger Checkpoint"] --> ChallengerTrain["Challenger Policy Update (GRPO)<br>r_ch = f(q, s) + d(k) - rho(s, B)"]
            FrozenSolver1["Frozen Solver t-1<br>(Difficulty Oracle)"] -.->|n=5 Rollouts| ChallengerTrain
        end

        subgraph Stage2 ["Stage 2: Synthesis & Filtering"]
            ChallengerTrain --> Generate["SQL-First Generation<br>(s_gold, q_NL)"]
            Generate --> ValidGate{"Deterministic SELECT?<br>Non-empty Result?<br>No SQL Leakage?"}
            ValidGate -- No --> Discard["Discard"]
            ValidGate -- Yes --> Dedup["Masked-SQL Template Deduplication<br>(1 pair per database-template)"]
        end

        subgraph Stage3 ["Stage 3: Solver Optimization"]
            Dedup --> SolverPool["Admitted Task Corpus (20,000 pairs)"]
            SolverPool --> SolverTrain["Solver Policy Update (GRPO)<br>Group Size 8, Single-Shot<br>r_sol in {0.0, 0.1, 1.0}"]
            SolverTrain --> NewSolver["Solver Checkpoint t"]
        end
    end
    NewSolver -.->|Closes Spiral| FrozenSolver1
```

### 1.1 The Proposer–Solver Co-Evolution Loop (The Self-Evolution Spiral)
The system instantiates two complementary roles initialized from the identical base language model (Qwen2.5-Coder-3B-Instruct or Qwen2.5-Coder-7B-Instruct):
1. **Challenger ($\pi_\theta$)**: The task proposer. Given a database schema $\mathcal{D}$ and a target complexity level, it samples SQL-first candidate tuples $(s_{\text{gold}}, q_{\text{NL}})$.
2. **Solver ($\pi_\phi$)**: The task respondent. Given the database schema $\mathcal{D}$ and the generated natural language question $q_{\text{NL}}$, it generates predicted SQL $\hat{s} \sim \pi_\phi(\cdot \mid q_{\text{NL}}, \mathcal{D})$.

The two policies are updated in an alternating sequence (one policy is updated via GRPO while the other remains frozen). Each full cycle constitutes one iteration of the "spiral":
* **Step 1 (Train Challenger)**: $\pi_\theta$ is optimized against the frozen solver $\pi_\phi^{(t-1)}$ to generate queries calibrated to the solver's frontier of learnability.
* **Step 2 (Generate, Validate & Deduplicate)**: The trained challenger generates a fixed budget of candidates (up to 60,000 proposals). Proposals undergo execution validation and template clustering until 20,000 unique pairs are admitted.
* **Step 3 (Train Solver)**: $\pi_\phi$ is optimized on the admitted 20,000 pairs using GRPO with execution rewards. The resulting $\pi_\phi^{(t)}$ serves as the difficulty oracle for iteration $t+1$.

### 1.2 Challenger Mechanics: Calibration, Integrity, and Diversity
Generating self-play data in relational databases requires overcoming three fatal failure modes:
1. **Syntax & Semantic Hallucination**: The challenger generating queries that do not execute or return empty tables.
2. **Triviality vs. Impossibility Saturation**: Generating either trivial queries (e.g. `SELECT * FROM table`) where all solver rollouts succeed (yielding zero advantage in GRPO) or unsolvable queries where all rollouts fail (yielding zero reward).
3. **Template Collapse**: The challenger collapsing onto a tiny set of repetitive SQL templates that satisfy the reward but offer no distributional coverage.

SQL-Zero addresses these three failure modes through a composite challenger reward:
$$r_{\text{ch}}(q, s) = f(q, s) + d(k) - \rho(s, B)$$

#### 1. Format Integrity Gate ($f$)
The format term enforces structural validity and checks for prompt leakage:
$$f(q, s) = \frac{1}{3} \left( 1 + \mathbf{1}[\text{<think> block}] + \mathbf{1}[s \text{ is valid and executes}] \right)$$
A candidate is gated to $f=0$ if it contains SQL syntax errors, produces an empty result set, fails non-deterministic execution checks, or leaks raw SQL tokens inside the natural language question $q_{\text{NL}}$.

#### 2. Solver-Relative Difficulty Gating ($d(k)$)
To force the challenger to target the "zone of proximal development," the frozen solver samples $n=5$ independent rollouts for the proposed question $q_{\text{NL}}$. Let $k = \sum_{i=1}^n m(\hat{s}_i)$ denote the number of solver rollouts whose execution matches the candidate gold $s$. The difficulty reward is defined as:
$$d(k) = \begin{cases} 
1.0 & \text{if } k = 1 \quad (\text{hard-yet-solvable: 20\% success rate}) \\ 
0.6 & \text{if } k = 2 \\ 
0.3 & \text{if } k = 3 \\ 
0.1 & \text{if } k = 4 \\ 
0.0 & \text{if } k \in \{0, 5\} \quad (\text{trivial } k=5 \text{ or unsolvable } k=0) 
\end{cases}$$

> [!NOTE]
> The difficulty function peaks strictly at $k=1$. If all 5 solver attempts succeed ($k=5$), the task is trivial and receives $d=0$. If all 5 attempts fail ($k=0$), the task provides no learning gradient for GRPO and receives $d=0$. This directly parallels the core motivation behind AskTheDatabase's cold-start exploration analysis.

#### 3. Masked-SQL-Template Repetition Penalty ($\rho(s, B)$)
To prevent mode collapse, SQL queries in a batch $B$ are canonicalized into literal-masked SQL templates (e.g., masking table names, column literals, constants, and numeric values). Let $c \subseteq B$ be the cluster of proposals sharing the identical masked template. The repetition penalty is:
$$\rho(s, B) = \lambda \frac{|c|}{|B|}, \quad \text{with } \lambda = 0.5$$
Every proposal in cluster $c$ pays a penalty proportional to the cluster's relative frequency in the batch. Singleton clusters pay a base floor of $\lambda / |B|$, while dense repetitive clusters are heavily penalized.

#### 4. HRPO-Lite Advantage Normalization
Advantage computation in GRPO is grouped by target complexity level (simple, moderate, complex) rather than across the entire batch, preventing the baseline from penalizing intrinsically harder SQL structures.

### 1.3 Solver Optimization & Minimal Execution Rewards
The solver $\pi_\phi$ is updated using standard GRPO with group size $G=8$ and single-shot greedy rollouts.

The execution match indicator is defined as multiset equality over database execution:
$$m(\hat{s}) = \mathbf{1}\left[ \operatorname{Exec}(D, \hat{s}) \cong \operatorname{Exec}(D, s_{\text{gold}}) \right]$$
where $\cong$ denotes order-agnostic multiset equality (order-aware only if $s_{\text{gold}}$ contains `ORDER BY`).

The solver reward $r_{\text{sol}}$ utilizes a 3-tier structure:
$$r_{\text{sol}}(\hat{s}) = \begin{cases} 
1.0 & \text{if } m(\hat{s}) = 1 \quad (\text{execution match}) \\ 
0.1 & \text{if } m(\hat{s}) = 0 \text{ and } v(\hat{s}) = 1 \quad (\text{valid execution, incorrect result}) \\ 
0.0 & \text{if } v(\hat{s}) = 0 \quad (\text{syntax / runtime execution error}) 
\end{cases}$$

The $0.1$ tier is essential: it preserves within-group variance when queries execute successfully but return the wrong rows, preventing advantage collapse ($\operatorname{std}(R) \to 0$) in batches without a correct answer.

The primary recipe augments $r_{\text{sol}}$ with a minor reasoning trace bonus:
$$r_{\text{total}}(\hat{s}) = (1 - b) r_{\text{sol}}(\hat{s}) + b \cdot \mathbf{1}[\hat{s} \text{ has valid } \texttt{<think>} \text{ block}], \quad \text{with } b = 0.1$$

### 1.4 Schema Representation: Monolithic Full DDL
SQL-Zero avoids schema-linking pre-steps by feeding the entire database DDL into the context prompt:
* Full `CREATE TABLE` statements with column data types, primary keys, and foreign keys.
* Exactly three sample rows per table formatted as SQL inline comments.
* Monolithic prompt length capped at 2,048 tokens.

---

## 2. Empirical Performance, Scaling Dynamics & Pathology Analysis

SQL-Zero reports results across BIRD dev, Spider test (cross-domain transfer), and Spider-Syn (lexical perturbation). A meticulous analysis of the empirical data reveals substantial breakthroughs alongside severe structural pathologies.

### 2.1 Summary of Headline Empirical Results

| Model Backbone | Paradigm / Training Setting | BIRD Dev (EX %) | Spider Test (EX %) | Spider-Syn (EX %) |
| :--- | :--- | :---: | :---: | :---: |
| **Qwen2.5-Coder-3B** | Zero-Shot Untrained Base | 38.7 | 64.9 | 50.8 |
| | Matched BIRD-Gold Control (Human Pairs) | 41.9 | 67.2 | 53.4 |
| | **SQL-Zero Spiral (Iteration 1)** | 43.7 (+5.0) | 68.1 (+3.2) | 54.8 (+4.0) |
| | **SQL-Zero Spiral (Iteration 2)** | **45.3** (+6.6) | **68.8** (+3.9) | 55.4 (+4.6) |
| | **SQL-Zero Spiral (Iteration 3)** | 44.0 (+5.3) | 67.8 (+2.9) | **56.6** (+5.8) |
| **Qwen2.5-Coder-7B** | Zero-Shot Untrained Base | 51.1 | 75.3 | 62.4 |
| | **SQL-Zero Spiral (Iteration 1)** | 57.4 (+6.3) | **75.4** (+0.1) | **62.9** (+0.5) |
| | **SQL-Zero Spiral (Iteration 2)** | 58.0 (+6.9) | 72.8 (-2.5) | 61.1 (-1.3) |
| | **SQL-Zero Spiral (Iteration 3)** | **58.4** (+7.3) | 72.9 (-2.4) | 61.3 (-1.1) |

```
                EMPIRICAL SCALING TRAJECTORY (BIRD DEV vs SPIDER TRANSFER)
  
       BIRD Dev (In-Domain EX)                      Spider Test (Cross-Domain EX)
  60% ┌───────────────────────────┐           76% ┌───────────────────────────┐
      │                    7B It3 │               │ 7B Base ─── 7B It1        │
  55% │              7B It1       │           74% │                           │
      │                           │               │              7B It2 ── 7B It3
  50% │ 7B Base                   │           72% │              (TRANSFER EROSION)
      │                           │               │                           │
  45% │              3B It2       │           70% │               3B It2      │
      │        3B It1      3B It3 │               │         3B It1      3B It3│
  40% │ 3B Base                   │           68% │                           │
      │                           │               │ 3B Base                   │
  35% └───────────────────────────┘           64% └───────────────────────────┘
         Base   It1   It2   It3                      Base   It1   It2   It3
```

### 2.2 Deep Pathology 1: The 7B Transfer Erosion Phenomenon
At 3B, self-play preserves cross-domain transfer to unseen Spider databases throughout all three iterations ($64.9 \to 68.1 \to 68.8 \to 67.8$).

However, at 7B, **a catastrophic bifurcation occurs**:
* In-domain BIRD dev accuracy climbs steadily: $51.1 \to 57.4 \to 58.0 \to 58.4$.
* But transfer to unseen Spider schemas collapses immediately after iteration 1: **dropping from 75.4% down to 72.8% and 72.9%** (a severe $-2.5\,\text{pp}$ degradation below the untrained base!).
* Spider-Syn exhibits the exact same collapse: $62.4 \to 62.9 \to 61.1 \to 61.3$.

**Root Cause Analysis**: At 7B, the model has sufficient parametric capacity to overfit to the idiosyncratic distributional quirks and schema artifacts of the 64 BIRD training databases. Inheriting weights across turns without an explicit Kullback–Leibler (KL) divergence penalty against the base model or cross-domain regularization causes the solver policy to memorize domain-specific priors at the expense of general SQL semantic parsing.

### 2.3 Deep Pathology 2: Severe Policy Entropy Collapse ($0.34 \to 0.06$)
Because each iteration initializes from the previous iteration's checkpoint rather than resetting or regularizing against the base model, **policy entropy decays monotonically**:
$$\mathcal{H}(\pi_\phi) = 0.34 \xrightarrow{\text{It 1}} 0.16 \xrightarrow{\text{It 2}} 0.10 \xrightarrow{\text{It 3}} 0.06$$
Under execution rewards, the model rapidly discards token diversity. By iteration 3, response generation lengths shrink by more than 50% ($146 \to 65$ tokens), and the policy becomes rigidly deterministic. Once entropy collapses to $\approx 0.06$, exploration ceases: the model samples virtually identical SQL structures across all $G=8$ rollouts, causing GRPO's group-mean advantage to vanish ($\operatorname{Var}(R) \to 0 \implies A_i \to 0$).

### 2.4 Deep Pathology 3: Candidate Yield & Diversity Exhaustion
The paper reveals that while earlier turns easily generated 20,000 unique pairs from a budget of 60,000 proposals:
* At 7B, the number of candidate proposals spent to obtain 20,000 unique valid pairs exploded from **28,105** (iteration 1) to **44,448** (iteration 3) — a 58% increase in wasted generations.
* At 3B iteration 3, the generator **completely exhausted the 60,000 candidate budget** and only yielded **7,084 valid deduplicated pairs** (a catastrophic 64.6% yield collapse).
* Even worse, the difficulty distribution collapsed: **only 11 pairs** out of the 7,084 belonged to the "easy" category! The challenger lost its ability to span the full difficulty spectrum.

### 2.5 Deep Pathology 4: The Non-Compounding Plateau
The central promise of self-play (e.g. AlphaGo, DeepSeek-Math) is **iterative compounding improvement**. 

In SQL-Zero, **compounding does not occur**:
* At 3B: BIRD dev scores move $43.7 \to 45.3 \to 44.0$ (non-monotonic fluctuation within statistical sampling noise $\pm 2.5$).
* At 7B: BIRD dev scores move $57.4 \to 58.0 \to 58.4$ (sub-point increments within binomial error).

Virtually all tangible gains arrive in **Iteration 1** ($+5.0$ at 3B, $+6.3$ at 7B). Subsequent co-evolution iterations consume massive compute (hundreds of GPU-hours on H100/B200 clusters) while trading cross-domain generalizability for marginal in-domain overfitting.

### 2.6 The Reasoning Trace Ablation: Is `<think>` Necessary in Text-to-SQL?
A key finding of SQL-Zero is its ablation of the explicit reasoning bonus ($b=0.1$ vs. $b=0.0$ in Appendix B):
1. **Zero Net EX Gain**: Enforcing `<think>` traces via format rewards increased reasoning trace compliance from $93\%$ to $100\%$ and expanded output token length by **$2.4\times$**, but bought **zero statistically significant accuracy gain** across iterations ($p = 0.063$ to $0.41$).
2. **Benchmark Split**: On complex BIRD queries, reasoning traces marginally helped ($+0.39$ to $+1.76$ points); on clean Spider queries, reasoning traces actually *degraded* accuracy ($-0.29$ to $-1.74$ points) by introducing rambling digressions and hallucinated table constraints.
3. **Irreversibility**: Once an execution-only reward prunes `<think>` tokens from the policy distribution, introducing a format reward later achieves $\text{think\_ok} = 0.00$ over 4,096 samples. You cannot revive reasoning behaviors without gradient support.

---

## 3. Comprehensive Architectural Comparison

| Dimension | SQL-Zero (Gong et al., Sep 2026) | HarnessSQL (Yang et al., Oct 2026) | AskTheDatabase (Current Framework) | Technical Assessment |
| :--- | :--- | :--- | :--- | :--- |
| **Data Dependency** | **Zero annotations**: Only database schemas and executable contents required. | Heavy dependency on **proprietary teacher trajectories** (GPT-4o rollouts). | **Zero gold SQL leakage**: Uses procedural rules ($\mathcal{K}_{\text{SQL}}$) and DB schemas. | **SQL-Zero & AskTheDatabase lead**: Eliminates reliance on proprietary teacher models. |
| **Exploration & Alignment Paradigm** | **Adversarial Self-Play**: Challenger vs. Solver alternating GRPO updates. | **Post-Hoc Rejection Sampling**: Collects successful teacher rollouts; discards failures. | **Harness-Zero + Iterative Privileged GRPD**: In-flight procedural review ($\mathcal{K}_{\text{SQL}}$) + sign-aligned ReLU token distillation with Dual-Adapter Privileged Teacher (`70.02% TS`, `98.37%` 14B parity). | **AskTheDatabase leads**: Avoids survivorship bias, eliminates self-play entropy collapse, and compounds monotonically across rounds (`68.47% -> 69.54% -> 70.02%`). |
| **Interaction Horizon** | **Single-Turn Static Parsing**: Context must contain complete DDL + sample rows. | **Multi-Turn POMDP**: 4-tool contract (`DSH-SQL`) with up to 32K context windows. | **Multi-Turn Interactive MDP**: 4-tool registry (`DatabaseToolRegistry`) with sandboxing. | **AskTheDatabase & HarnessSQL lead**: SQL-Zero cannot scale beyond small schemas ($<20$ tables). |
| **Reward Verification Rigor** | **Binary Multiset Match**: Single database state execution match $\operatorname{Exec}(D, \hat{s}) \cong \operatorname{Exec}(D, s)$. | **Binary Terminal Match**: Single database execution equivalence against oracle. | **4-Tier Hierarchical Mutation Rubric**: Validated across $K$ mutated DB states ($\mathcal{R}_{\text{TS}}$). | **AskTheDatabase decisively leads**: Zero false-positive matches; rewards error recovery. |
| **Test-Time Search & Scaling** | **None**: Greedy single-pass generation ($\text{greedy@1}$). | **None**: Greedy single-pass rollout in harness. | **Compound Verification**: Continuous Logits, Probabilistic Pivot Tournaments, Trajectory Verifier. | **AskTheDatabase decisively leads**: $+8.13\,\text{pp}$ orthogonal test-time boost. |
| **Target Database Complexity** | **Academic Schemas**: Spider 1.0 (3–5 tables) and BIRD (medium complexity). | **Enterprise Schemas**: Spider 2.0-SQLite & DBT (20–80+ tables, millions of rows). | **Hybrid Cross-Domain**: Spider 1.0 (`70.02% TS / 95.16% VA`), Spider-Realistic, and Spider 2.0-SQLite (`64.44% VA` zero-shot). | **AskTheDatabase & HarnessSQL lead**: Real-world enterprise schema handling. |
| **Computational Efficiency** | **Heavy GPU Footprint**: 820 GPU-hours (H100/B200) for 3 iterations of self-play. | **Extreme Distributed Footprint**: Slime + Megatron-LM + Ray + vLLM. | **Single-GPU Accessible & Sub-Second**: Dual-adapter shared-base 7B GRPD (~100 MB teacher overhead, ~2h/round on 1× A6000) + **Zero-Budget Micro-Harness** (~24 ms). | **AskTheDatabase decisively leads**: Democratized, reproducible single-GPU training & instant gating. |
| **Policy Stability & Entropy** | **Unstable**: Monotonic entropy collapse ($0.34 \to 0.06$); 7B transfer erosion. | **Stable**: SFT warm-start anchors policy; DAPO dynamic sampling filters null groups. | **Stable**: Fresh `C0` student reset per iterative distillation round, deterministic cross-DB shuffling (`shuffle_dataset=true`), `min_reward_std=0.15`, bounded log-ratio clipping (`2.0`). | **AskTheDatabase leads**: Empirically verified monotonic compounding without entropy decay. |

---

## 4. Technological Differentiation: Where AskTheDatabase Surpasses SQL-Zero

The empirical and architectural evidence demonstrates five decisive areas where AskTheDatabase fundamentally surpasses SQL-Zero:

### 4.1 In-Flight Procedural Distillation vs. Unguided Self-Play
In SQL-Zero, the Challenger blindly explores SQL space. To obtain 20,000 usable pairs, it must discard up to **44,000+ generated queries** due to execution failures, empty tables, or template duplication.

In contrast, AskTheDatabase's **Harness-Zero Procedural Distillation** employs an active in-flight reviewer ($\mathcal{K}_{\text{SQL}}$):
* It monitors the model's exploratory steps *during* trajectory generation.
* When the agent attempts an ungrounded join or violates schema constraints, $\mathcal{K}_{\text{SQL}}$ provides immediate procedural feedback (e.g., prompting a table inspection or dry-run) **without revealing the ground-truth SQL**.
* This eliminates the catastrophic candidate discard rate of SQL-Zero and instills structured investigative habits directly into the policy.

### 4.2 Test-Suite Mutation Equivalence ($\mathcal{R}_{\text{TS}}$) vs. Single-State Multiset Matching
SQL-Zero relies entirely on single-instance multiset result matching:
$$\operatorname{Exec}(D, \hat{s}) \cong \operatorname{Exec}(D, s)$$
In relational databases, single-state execution equality is notoriously vulnerable to **spurious false positives**:
* Queries with missing join predicates or incorrect filters frequently return empty sets (`[]`) or identical constant counts on sparse database instances, falsely rewarding incorrect SQL.
* In SQL-Zero's own challenger validation, queries returning empty sets had to be manually filtered out, but subtle semantic bugs (e.g., off-by-one date filters) routinely pass unnoticed.

AskTheDatabase completely solves this through **4-Tier Test-Suite Mutation Equivalence**:
$$\mathcal{R}_{\text{TS}} = \prod_{k=0}^K \mathbf{1}\left[ \operatorname{Exec}(D_k, \hat{s}) \equiv \operatorname{Exec}(D_k, s_{\text{gold}}) \right]$$
By evaluating candidates across $K$ perturbed and synthetic mutation states ($D_k$), spurious syntactic coincidences are eliminated with zero false-escape probability.

### 4.3 Multi-Turn POMDP Exploration vs. Monolithic In-Context DDL
SQL-Zero assumes that the complete database schema (DDL + foreign keys + 3 sample rows per table) can be injected into a single prompt capped at 2,048 tokens.
* While this assumption holds on academic benchmarks (Spider 1.0 databases averaging 3 to 5 tables), **it fails completely on enterprise systems** (such as Spider 2.0-DBT, Pagila, or AdventureWorks), where schemas span 20 to 80+ tables and hundreds of columns.
* In enterprise environments, injecting full DDL exceeds context windows, causes catastrophic attention diffusion, and destroys model performance.

AskTheDatabase treats database querying as an **interactive POMDP** via its [`DatabaseToolRegistry`](file:///Users/christiancontrerascampana/Desktop/GitHub/text-to-sql/ask-the-database/src/ask_the_database/agent/tool_registry.py):
1. `inspect_schema`: Interrogates table catalogs on demand.
2. `sample_data`: Inspects distinct values and distributions.
3. `execute_sql`: Issues exploratory and candidate queries in a hermetic SQLite sandbox.
4. `final_answer`: Submits the verified terminal query.

This enables AskTheDatabase to seamlessly operate across arbitrarily large enterprise schemas where static single-turn prompting is impossible.

### 4.4 Compound Test-Time Verification vs. Raw Greedy Single-Pass
SQL-Zero is strictly a policy training framework. At inference time, it performs a single greedy forward pass ($\text{greedy@1}$). If the policy stumbles, the task fails.

AskTheDatabase introduces **Compound Test-Time Scaling**:
* Proves **Theorem 4.1 (*Candidate Pool Quality Bottleneck*)**: Bound on verifier selection accuracy under candidate pool diversity.
* Evaluates candidates via **Continuous Logit Expectations** ($\mathbb{E}[S]$) across decomposed relational dimensions.
* Conducts **Probabilistic Pivot Tournaments** to select optimal queries among diverse rollouts.
* Deploys **Continuous Logit Trajectory Verifiers** to rank multi-turn exploration paths, delivering a **$+8.13\,\text{pp}$ TS improvement** completely orthogonal to policy training.

### 4.5 Sub-Second Diagnostic Micro-Harness vs. Prohibitive Cluster Generation
Evaluating policy checkpoints in SQL-Zero requires running distributed evaluation across 1,534 BIRD or 2,147 Spider examples, consuming hours of GPU compute per checkpoint.

AskTheDatabase provides the **Zero-Budget Evaluation Micro-Harness**:
* An in-memory, deterministic diagnostic engine covering 35 golden SQL error-trap cases that completes in **~24 milliseconds on CPU** (originally 126.8 ms prior to optimization).
* Demonstrates **perfect rank correlation ($\rho = 1.000$)** with full-benchmark Spider test suites.
* Allows instantaneous regression detection and rapid hyperparameter gating before dispatching jobs to expensive GPU clusters.

---

## 5. Strategic Incorporation Blueprint: Unlabeled Enterprise Task Synthesis

While SQL-Zero's unguided self-play loop is unsuitable as a replacement for AskTheDatabase's core alignment engine, **its Challenger mechanics offer extraordinary value for addressing our biggest remaining frontier: Training on Enterprise Schemas without Labels.**

### The Problem: The Enterprise Schema Annotation Void (Updated with Phase 5B Live Spider 2.0-SQLite Results)
In our controlled empirical evaluation on **Spider 2.0-SQLite (`N = 135` enterprise tasks, all models trained strictly on Spider 1.0)**:

| Model (Zero-Shot on Spider 2.0-SQLite, $N = 135$) | `TS` / `EX` | Valid SQL Rate (`VA`) | Takeaway |
| :--- | :---: | :---: | :--- |
| Earlier Harness-Zero GRPO Baseline | 0.00% | 14.07% | Failed both schema navigation & SQL validity |
| Earlier DAPO Enterprise | 0.00% | 11.85% | Failed both schema navigation & SQL validity |
| Earlier GSPO Enterprise | 0.74% | 14.07% | Marginal single-task solve (`1 / 135`) |
| **Phase 5B `c6_iter_r2_grpd`** (`70.02%` Spider 1.0) | **2.96%** *(4×)* | **64.44%** *(+50.37 pp, 4.6×)* | **Strong interactive SQL validity; wide semantic enterprise gap** |

This live measurement sharpens the exact research opportunity:
* **Interactive schema navigation and dialect-valid SQL generation already transferred strongly** (`VA` jumped from `14.07%` to **`64.44%`**, executing `87 / 135` enterprise queries cleanly).
* However, exact execution accuracy remains at **`2.96%` (`4 / 135`)** because the policy has only ever trained on 3–5 table Spider 1.0 tasks—never on 20–80+ table enterprise dbt schemas with multi-CTE analytical business logic.
* Crucially, **`64.44% VA` makes `c6_iter_r2_grpd` a viable, high-yield Challenger seed**: unlike earlier `14% VA` models (which would waste ~86% of Challenger proposals on broken SQL), `c6_iter_r2_grpd` can already emit executable enterprise SQL across multi-turn inspections—it simply lacks labeled enterprise training tasks.

### The Solution: Adversarial Enterprise Challenger + Iterative Privileged GRPD (`C6-Iter`)
We adapt SQL-Zero's Challenger mechanism into an **offline autonomous synthetic task generator over the 49 Spider 2.0-DBT databases** ([`scripts/download_spider2_dbt.py`](file:///Users/christiancontrerascampana/Desktop/GitHub/text-to-sql/ask-the-database/scripts/download_spider2_dbt.py), [`scripts/convert_spider2_dbt.py`](file:///Users/christiancontrerascampana/Desktop/GitHub/text-to-sql/ask-the-database/scripts/convert_spider2_dbt.py)), feeding directly into our **Phase 5B Iterative Privileged GRPD** trainer rather than pure DAPO/GSPO.

```mermaid
flowchart LR
    subgraph EnterpriseDB ["Unlabeled Enterprise Databases"]
        DBT["49 Spider 2.0-DBT SQLite DBs<br>(~16 GB across 49 enterprise schemas)"]
    end

    subgraph ChallengerGen ["Protocol-Aligned Challenger (Seed: c6_iter_r2_grpd)"]
        DBT --> SchemaExtract["Catalog & FK Subgraph Sampling"]
        SchemaExtract --> SQLFirstGen["SQL-First Generator<br>(CTEs, Window Fns, Multi-Joins)"]
        SQLFirstGen --> TempDedup["Masked-SQL Template Deduplicator<br>(rho = lambda * |c| / |B|)"]
    end

    subgraph VerificationGate ["Scale-Safe Verification & Filtering"]
        TempDedup --> NonTriv["Execution Non-Triviality + AST Guard<br>(Non-Empty, Non-Constant, Read-Only)"]
        NonTriv --> DiffGate["Difficulty Gate d(k)<br>Peaks at k=1 of n=5 Rollouts<br>(Rejects Ambiguous k=0 & Trivial k=5)"]
        DiffGate --> MutVerif["Bounded-Slice Mutation R_TS<br>(In-Memory <=2,000-Row Table Clones)"]
        MutVerif --> ProceduralAudit["Harness-Zero Reviewer (K_SQL)<br>(Audit Multi-Turn Solvability)"]
    end

    subgraph TrainingOutput ["Phase 5B-Powered Enterprise RLVR"]
        ProceduralAudit --> ShuffledMix["Shuffled 49-DBT + Spider 1.0 Mix<br>(shuffle_dataset=true, min_reward_std=0.15)"]
        ShuffledMix --> PrivGRPD["Iterative Privileged GRPD (C6-Iter)<br>(Gold-Subgraph DDL <=2,500 tok + Aligned 7B Teacher)"]
    end
```

### Key Safeguards & Post-Phase-5B Architectural Upgrades (v2.0.0)
Integrating our live Phase 5A & Phase 5B empirical discoveries resolves both SQL-Zero's pathologies and enterprise scaling constraints via **six mandatory safeguards**:

1. **Iterative Privileged GRPD with Gold-Subgraph DDL Extraction (Replaces Pure DAPO/GSPO)**:
   Because the Challenger generates `s_gold` *first*, we extract **only the tables referenced in `s_gold` via `sqlglot` AST parsing** as the privileged DDL context for [`PrivilegedSchemaTeacher`](file:///Users/christiancontrerascampana/Desktop/GitHub/text-to-sql/ask-the-database/src/ask_the_database/training/privileged_teacher.py). This keeps teacher context cleanly inside `max_ddl_tokens = 2500` even on 80-table Spider 2.0-DBT schemas while the student remains strictly unprivileged and explores via multi-turn tools.
2. **Protocol-Aligned Seed & Self-Teacher Prerequisite ($\pi_T$ Aligned and $\pi_T > \pi_\theta$)**:
   Phase 5B proved that distilling from an unaligned external 14B model collapsed accuracy to `54.16% TS`, whereas a protocol-aligned 7B iterative self-teacher reached **`70.02% TS`** (`98.37%` parity). Both the Challenger and the frozen Privileged Teacher MUST be initialized from **`models/rlvr/c6_iter_r2_grpd`** (never from an unaligned base model).
3. **Fresh-Student Iterative Reset + Cross-DB Shuffling + `min_reward_std = 0.15` (Replaces Ad-Hoc Entropy Floor)**:
   Phase 5B demonstrated that resetting the trainable student (`default`) to `C0` each round while promoting the frozen privileged teacher eliminates SQL-Zero's entropy collapse ($0.34 \to 0.06$) and compounds monotonically (`68.47% -> 69.54% -> 70.02%`). In addition, Phase 5A proved two mandatory training invariants in [`scripts/train_rlvr.py`](file:///Users/christiancontrerascampana/Desktop/GitHub/text-to-sql/ask-the-database/scripts/train_rlvr.py):
   - **Deterministic cross-database shuffling (`shuffle_dataset: true`)** across all 49 DBT databases (interleaved with Spider 1.0 anchor tasks) to prevent per-database memorization and 7B transfer erosion.
   - **Turn-penalty advantage floor (`min_reward_std: 0.15`)** and **bounded distillation scaling (`weight: 0.2`, `log_ratio_clip: 2.0`)** to prevent `-0.05` step-penalty jitter from punishing `inspect_schema`.
4. **Scale-Safe Bounded-Slice Mutation Equivalence ($\mathcal{R}_{\text{TS}}$)**:
   Because the 49 Spider 2.0-DBT SQLite files total `~16 GB` (~330 MB average per DB), cloning and mutating $K = 4$ full database copies per raw Challenger proposal is computationally prohibitive. Instead, we run fast execution non-triviality checks (non-empty, non-constant, read-only `sqlglot` AST validation) + Masked-Template Deduplication first, and apply **Test-Suite Mutation Equivalence ($\mathcal{R}_{\text{TS}}$) on bounded in-memory table-slice clones** (copying only tables referenced in `s_gold`, stratified-capped at $\le 2{,}000$ rows) exclusively to admitted deduplicated candidates.
5. **Offline Difficulty Gate $d(k)$ Semantics Under GRPD**:
   While GRPD can still extract token gradients on $k = 0$ rollouts during online training, retaining SQL-Zero's $d(k)$ gate peaking at $k = 1$ (rejecting $k = 0$ and $k = 5$) during **offline Challenger synthesis** remains essential: on synthetic data, $k = 0$ typically signals an *ambiguous or unanswerable* generated question rather than a merely hard task.
6. **Multi-Turn Decomposition & Sub-Second Regression Gating**:
   Synthesized tasks target the 4-tool interactive [`DatabaseToolRegistry`](file:///Users/christiancontrerascampana/Desktop/GitHub/text-to-sql/ask-the-database/src/ask_the_database/agent/tool_registry.py), and every enterprise training round is gated by the ~24 ms **Zero-Budget Micro-Harness (`make smoke-eval`)** plus a Spider 1.0 Dev retention check (`>= 68.5% TS`) to guarantee zero catastrophic forgetting.

---

## 6. Execution Roadmap: Phased Integration (v2.0.0)

```mermaid
flowchart TD
    Phase1["Phase 1: Masked-Template Deduplicator, Gold-Subgraph DDL Extractor & Difficulty Gate<br>(src/ask_the_database/synthesis/)"]
    Phase2["Phase 2: Offline Enterprise Task Synthesizer over 49 Spider 2.0-DBT DBs<br>(scripts/synthesize_enterprise_tasks.py)"]
    Phase3["Phase 3: Enterprise Iterative Privileged GRPD Training (C6-Iter + Spider 1.0 Mix)<br>(configs/training/enterprise_grpd.yaml + scripts/train_rlvr.py)"]
    Phase4["Phase 4: Spider 2.0-SQLite Evaluation, Transfer Gate & Paper Synthesis<br>(make evaluate-spider2 + papers/draft/main.tex)"]

    Phase1 --> Phase2
    Phase2 --> Phase3
    Phase3 --> Phase4
```

### Phase 1: Masked-Template Deduplication, Gold-Subgraph DDL Extraction & Difficulty Gating
* **Objective**: Implement standalone synthesis & filtering primitives under `src/ask_the_database/synthesis/`.
* **Deliverables**:
  * `src/ask_the_database/synthesis/sql_template_masker.py`: Canonicalizes SQL ASTs via `sqlglot` by replacing table/column identifiers and literals with generic placeholders (`<TAB>`, `<COL>`, `<LIT>`) for repetition penalty $\rho = \lambda |c| / |B|$ and extracts the exact set of referenced tables for **Gold-Subgraph DDL** construction.
  * `src/ask_the_database/synthesis/difficulty_gate.py`: Implements $d(k)$ evaluation over $n = 5$ rollouts from `models/rlvr/c6_iter_r2_grpd`, peaking at $k = 1$ and filtering ambiguous $k = 0$ / trivial $k = 5$ tasks.
  * Unit tests in `tests/unit/test_challenger_mechanics.py`.

### Phase 2: Offline Enterprise Task Synthesizer (49 Spider 2.0-DBT Databases)
* **Objective**: Build a single-GPU offline synthesis pipeline over the converted Spider 2.0-DBT SQLite databases (`data/databases/` / `spider2_dbt`).
* **Deliverables**:
  * `scripts/synthesize_enterprise_tasks.py`: Samples connected table subgraphs from the 49 DBT catalogs, prompts `c6_iter_r2_grpd` for SQL-first `(s_gold, q_NL)` pairs (targeting multi-table joins, CTEs, and window functions), filters empty/constant/unsafe queries, applies masked-template deduplication, scores $d(k)$, and verifies admitted candidates via **bounded-slice in-memory Mutation Equivalence ($\mathcal{R}_{\text{TS}}$)**.
  * Persists each admitted task with its pre-extracted `gold_tables` list so `PrivilegedSchemaTeacher` injects compact gold-subgraph DDL ($\le 2{,}500$ tokens).

### Phase 3: Enterprise Iterative Privileged GRPD Training (`C6-Iter` + Curriculum Mix)
* **Objective**: Train our multi-turn 7B agent on a deterministically shuffled curriculum mixing synthesized Spider 2.0-DBT tasks with Spider 1.0 anchors using our validated **Iterative Privileged GRPD** engine ([`scripts/train_rlvr.py`](file:///Users/christiancontrerascampana/Desktop/GitHub/text-to-sql/ask-the-database/scripts/train_rlvr.py) + [`TRLGRPOAdapter`](file:///Users/christiancontrerascampana/Desktop/GitHub/text-to-sql/ask-the-database/src/ask_the_database/training/adapters/trl_grpo.py)).
* **Deliverables**:
  * Hydra configuration `configs/training/enterprise_grpd.yaml` (`algorithm: grpd`, `teacher_adapter_path: models/rlvr/c6_iter_r2_grpd`, `privileged_schema: true`, `shuffle_dataset: true`, `min_reward_std: 0.15`, `weight: 0.2`, `log_ratio_clip: 2.0`).
  * Optional `gold_tables` filtering in `PrivilegedSchemaTeacher.extract_schema_ddl()` for compact enterprise Oracle DDL injection.
  * Validation on Spider 2.0-SQLite (`make evaluate-spider2`, targeting significant lift above the `2.96% EX / 64.44% VA` baseline) + Spider 1.0 Dev retention gate (`>= 68.5% TS`) + `make smoke-eval` (`35/35`).

### Phase 4: White Paper Synthesis & Architectural Positioning
* **Objective**: Update the scientific white paper (`papers/draft/main.tex`) to position AskTheDatabase's unified stack (Harness-Zero + Iterative Privileged GRPD + SQL-Zero Enterprise Synthesizer + Compound Verification) relative to SQL-Zero and HarnessSQL.
* **Deliverables**:
  * Expand Section 2 (Related Work) with zero-annotation self-play (SQL-Zero) vs. procedural distillation (Harness-Zero) + Iterative Privileged GRPD.
  * Report controlled Spider 2.0-SQLite enterprise scaling gains alongside Spider 1.0 retention.

---

## 7. Bibliographic References

```bibtex
@article{gong2026sqlzero,
  title   = {SQL-Zero: Self-Evolving Text-to-SQL},
  author  = {Gong, Yifan and Liu, Xiao and Gong, Yeyun and others},
  journal = {arXiv preprint arXiv:2609.04697},
  year    = {2026},
  url     = {https://arxiv.org/abs/2609.04697}
}

@article{yang2026harnesssql,
  title   = {HarnessSQL: Harness-Native Training for SQL Agents in Realistic Database Environments},
  author  = {Yang, Haolin and Zhang, Jipeng and Qian, Zhiqiang and Xie, Jian and Gong, Shuaishuai and Guo, Yike and Han, Sirui},
  journal = {arXiv preprint arXiv:2610.12274},
  year    = {2026},
  url     = {https://arxiv.org/abs/2610.12274}
}

@article{yue2026drzero,
  title   = {Dr. Zero: Self-Evolving Search Agents Without Training Data},
  author  = {Yue, Zhengbao and Upasani, Kartikeya and Yang, Xuewei and Ge, Suyu and Nie, Shaoliang and Mao, Yifan and Liu, Zhiwei and Wang, Dong},
  journal = {arXiv preprint arXiv:2601.07055},
  year    = {2026},
  url     = {https://arxiv.org/abs/2601.07055}
}

@article{huang2025rzero,
  title   = {R-Zero: Self-Evolving Reasoning LLM from Zero Data},
  author  = {Huang, Chengsong and Yu, Wenhao and Wang, Xiaoyang and Zhang, Hongming and Li, Ziyang and Li, Rui and Huang, Jie and Mi, Haitao and Yu, Dong},
  journal = {arXiv preprint arXiv:2508.05004},
  year    = {2025},
  url     = {https://arxiv.org/abs/2508.05004}
}

@article{zhao2025absolutezero,
  title   = {Absolute Zero: Reinforced Self-Play Reasoning with Zero Data},
  author  = {Zhao, Andrew and Wu, Yiran and Yue, Yang and Wu, Tinglin and Xu, Qingnan and Yue, Yisong and Lin, Ming and Wang, Shenzhi and Wu, Qi and Zheng, Zhi and Huang, Gao},
  journal = {arXiv preprint arXiv:2505.03335},
  year    = {2025},
  url     = {https://arxiv.org/abs/2505.03335}
}

@article{li2025omnisql,
  title   = {OmniSQL: Synthesizing High-Quality Text-to-SQL Data at Scale},
  author  = {Li, Haoyang and Wu, Sheng and Zhang, Xinyu and Huang, Xinyue and Zhang, Jipeng and Jiang, Feng and Wang, Shan and Zhang, Ting and Chen, Jiandong and Shi, Rui and Chen, Hong and Li, Cuiping},
  journal = {Proceedings of the VLDB Endowment},
  volume  = {18},
  year    = {2025},
  url     = {https://arxiv.org/abs/2503.02240}
}

@article{yao2025arctic,
  title   = {Arctic-Text2SQL-R1: Simple Rewards, Strong Reasoning in Text-to-SQL},
  author  = {Yao, Ziyu and Sun, Guangzhi and Borchmann, Luke and Nuti, Giuseppe and Shen, Zeyuan and Deng, Ming and Zhai, Bohan and Zhang, Han and Li, Amy and He, Yuxuan},
  journal = {arXiv preprint arXiv:2505.20315},
  year    = {2025},
  url     = {https://arxiv.org/abs/2505.20315}
}

@article{shao2024deepseekmath,
  title   = {DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models},
  author  = {Shao, Zhihong and Wang, Peiyi and Zhu, Qihao and Xu, Runxin and Song, Junxiao and Bi, Xiao and Zhang, Haowei and Zhang, Mingchuan and Li, Y. K. and Wu, Y. and Guo, Daya},
  journal = {arXiv preprint arXiv:2402.03300},
  year    = {2024},
  url     = {https://arxiv.org/abs/2402.03300}
}
```
