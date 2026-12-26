# Enterprise Schema Caveats & Production Agentic Text-to-SQL Guidance

> [!IMPORTANT]
> **Key Operational Caveat**: For large enterprise schemas (**hundreds of tables or 1,000+ columns**), **single-pass text-to-SQL models are generally insufficient on their own** and require an **agentic, multi-step self-correction workflow** paired with retrieval and business-logic grounding.

---

## 1. Benchmark Reality: Academic vs. Enterprise Schemas

On benchmarks like **Spider 2.0**, which simulate real-world enterprise data warehouses (such as BigQuery, Snowflake, and multi-layered dbt warehouses), even top frontier models drop from **`~85%+` accuracy** on small academic schemas to **under `20%–35%`** when asked to generate SQL in a single pass.

AskTheDatabase's own cross-benchmark evaluation reflects this structural gap (see [`docs/evaluation_leaderboard.md`](evaluation_leaderboard.md)): our promoted 7B multi-turn agent (`enterprise_grpd`) reaches **`70.02% TS / 95.55% VA`** on Spider 1.0 Dev (3–5 tables per database), whereas on Spider 2.0-SQLite (20–80+ tables with external business-logic documents) valid SQL execution climbs to **`68.89% VA`** while exact execution accuracy remains bounded at **`2.96% EX`** without external knowledge retrieval and extended exploration budgets (tracked in [Issue #128](https://github.com/chrisjcc/ask-the-database/issues/128)).

---

## 2. Why Single-Pass Models Fail on Enterprise Schemas

1. **Context Dilution ("Lost in the Middle")**:
   Dumping 500 table definitions into a single prompt degrades attention, causing the LLM to hallucinate join keys or pick the wrong table among several similarly named ones (e.g., `orders_raw` vs. `orders_clean` vs. `fact_orders_daily`).
2. **Opaque Cell Values**:
   Schemas expose column names and data types, not actual stored values. Without inspecting the underlying data, a model cannot reliably know whether a `status` column stores `'ACTIVE'`, `'active'`, `'1'`, or `TRUE`, or how dates and composite IDs are formatted.
3. **Undocumented Business Logic**:
   Enterprise metrics (e.g., *"net recurring revenue"*, RFM segmentation thresholds, attribution windows) rely on company-specific filtering rules and definitions that **cannot be inferred from DDL statements alone**.

---

## 3. Core Components of an Enterprise Agentic Text-to-SQL Pipeline

Instead of a single prompt-to-SQL call, production systems wrap models like **OmniSQL**, **Qwen2.5-Coder**, or AskTheDatabase's fine-tuned `enterprise_grpd` checkpoint inside a multi-step agent loop composed of four core layers:

1. **Dynamic Schema Linking (Retrieval)**:
   Before writing SQL, a retrieval step (using vector embeddings + keyword/BM25 search over table descriptions and column metadata) narrows 1,000+ tables down to the **top 5–15 relevant tables**.
2. **Data Probing & Sample Inspection**:
   The agent executes lightweight exploratory queries (e.g., `SELECT DISTINCT status FROM orders LIMIT 10`) to verify date formats, enum values, and nullability before assembling the final query.
3. **Semantic Layer / RAG Integration**:
   The agent retrieves verified SQL snippets, KPI definitions, and canonical join rules from a semantic layer (such as **dbt MetricFlow** or **Cube**) or a curated documentation store.
4. **Execution-Guided Self-Correction**:
   When candidate SQL runs against a **read-only database sandbox**:
   * **Syntax / Schema Errors**: If the database throws a `column does not exist` or dialect error, the error trace is fed back to the model to rewrite the query (typically capped at **2–3 retries**).
   * **Empty Result Checking**: If a syntactically valid query returns `0` rows, the agent inspects its `WHERE` clauses to verify whether an overly strict filter or wrong string casing caused a false empty set.

---

## 4. How AskTheDatabase Maps to These Four Components

Users deploying AskTheDatabase checkpoints (such as `chrisjcc/ask-the-database` / `enterprise_grpd`) on large production warehouses should understand which layers are **built in** versus which layers must be **supplied by the surrounding enterprise stack**:

| Enterprise Pipeline Component | Built Into AskTheDatabase Today? | Production Guidance / Follow-Up |
| :--- | :---: | :--- |
| **1. Dynamic Schema Linking (Retrieval)** | **Partial** — Progressive `inspect_schema(table_names)` avoids dumping full DDL upfront | For warehouses with 100–1,000+ tables, add a vector + BM25 table/column retriever upstream to shortlist the top 5–15 tables before the agent loop begins. |
| **2. Data Probing & Sample Inspection** | **Yes (Native)** — Multi-turn `sample_data` and read-only `execute_sql` tools (`DatabaseToolRegistry`) | Encourage exploratory `SELECT DISTINCT ... LIMIT 10` checks and increase `max_turns` beyond `5` on wide schemas. |
| **3. Semantic Layer / RAG Integration** | **Not Yet Native** *(External Layer)* | Inject curated KPI definitions, dbt MetricFlow / Cube specs, and domain documentation into context (also tracked for Spider 2.0 `external_knowledge` ingestion in [Issue #128](https://github.com/chrisjcc/ask-the-database/issues/128)). |
| **4. Execution-Guided Self-Correction** | **Yes (Core)** — Read-only `SQLiteEnvironment` with `sqlglot` AST write-protection, timeouts, row caps, and RL-trained error recovery (`MRR`) | Add an explicit empty-result verification trigger in production wrappers when a valid query returns `0` rows, and keep retry caps bounded (`2–3` retries). |

---

## 5. External Benchmark Landscape & Evaluation Roadmap

### 5.1 Canonical Text-to-SQL Benchmark Landscape (Metrics & Snapshot Top-3)

To position AskTheDatabase checkpoints against external state-of-the-art systems across increasing schema and interaction complexity, the table below summarizes the four canonical academic/community benchmarks, their official ranking metrics, and a **date-stamped Top-3 snapshot** *(December 2026; always verify live standings on each linked leaderboard)*:

| Benchmark | Scope & Schema Complexity | Primary Ranking Metric(s) | Snapshot Top-3 / Frontier Reference *(Dec 2026)* | Fit for AskTheDatabase |
| :--- | :--- | :--- | :--- | :--- |
| **[Spider 1.0](https://yale-lily.github.io/spider)** *(frozen Feb 2024)* | Clean academic SQLite (`3–5` tables; `1,034` Dev) | **Test-Suite Acc (`TS`)**, **Execution Acc (`EX`)** | 1. MiniSeek (`~91.2%` EX)<br>2. DAIL-SQL + GPT-4 + SC (`86.6%` EX)<br>3. DAIL-SQL + GPT-4 (`86.2%` EX) | **Already integrated** (`enterprise_grpd = 70.02% TS / 73.69% EX` on 7B; empirical 14B GRPO in progress) |
| **[BIRD-SQL](https://bird-bench.github.io/)** | Noisy realistic SQLite + external knowledge hints (`1,534` Dev / `1,789` Test) | **Execution Acc (`EX`)**, **Reward-based Valid Efficiency Score (`R-VES`)** | 1. **SiriusAI-SQL** *(Tencent Data Computing Platform Dept.)* (`79.53%` Dev / **`83.62%`** Test EX)<br>2. **AskData** (`83.40%` Test EX)<br>3. **GrainSQL** (`82.95%` Test EX)<br>*(Human Performance — Data Engineers + DB Students: **`92.96%`** Test EX)* | **Highest-ROI next new benchmark** — 100% SQLite, directly evaluates opaque cell values + external business-logic hints |
| **[Spider 2.0-Lite](https://spider2-sql.github.io/)** | Enterprise multi-dialect (`547` tasks: BigQuery, Snowflake, `135` SQLite; `1,000+` cols) | **Execution Acc (`EX@1`)** *(flexible vector/CSV matching)* | 1. **DivSkill-SQL** *(Snowflake AI Research × UCSD)*<br>2. **SOMA-SQL** *(Oracle OCI, `~72.02%` EX@1)*<br>3. **DecisionX Agent** (`71.84%`)<br>*(SQLite-only agents: `~52.9%`)* | **Partially integrated (`spider2_sqlite`, `135` tasks)** — fair scoring unlocked by [Issue #128](https://github.com/chrisjcc/ask-the-database/issues/128) |
| **[BIRD-Interact](https://bird-interact.github.io/)** | Dynamic multi-turn interactive (`600` tasks: `410` read-only Query + `190` CRUD Management; `c-Interact` & `a-Interact`) | **Success Rate (`SR`)**, **BIRD COINs** *(interaction efficiency)*, **Normalized Global Reward (`Reward*`)** | Raw unassisted frontier LLMs: **`~8%–24%`** SR *(e.g., `~17%` GPT-5 `a-Interact`)*;<br>Semantic-layer enterprise pipelines *(e.g., AtScale Query Track)*: **`~55.6%`** SR | **Stretch benchmark** — **Query Track (`410` read-only tasks)** only (`190` CRUD Management tasks conflict with our read-only sandbox); requires user-clarification tool + HKB retriever |

### 5.2 Supporting Industry Evidence & Non-Comparable Vendor Benchmarks

* **Semantic-Layer Impact on BIRD-Interact (AtScale)**: Independent industry evaluations on the BIRD-Interact Query Track (e.g., [AtScale's BIRD-Interact benchmark study](https://www.atscale.com/resource/lp-bird-interact-benchmark-ebook/)) report task resolution climbing from **`~10%–20%`** for raw unassisted frontier LLMs to **`~55.6%` SR** when paired with a managed semantic layer. This provides direct empirical support for **Component #3 (Semantic Layer / RAG Integration)** above, though it measures a full semantic-layer system rather than a standalone LLM.
* **Why Audited Vendor Subsets Are Excluded as Primary Targets**: Informal vendor benchmarks (such as [AIMultiple's AIM-Text-to-SQL panel](https://aimultiple.com/text-to-sql), which evaluates a custom frozen BIRD-SQL subset with up to 9 tool calls, per-model filtered denominators, and audited/relaxed equivalence credit) and informational overview pages (such as [OpenLM's Text2SQL overview](https://openlm.ai/text2sql-leaderboard/)) are useful for industry awareness but are **not** apples-to-apples with strict automated `EX`/`TS` scoring on canonical benchmarks.

### 5.3 Recommended Benchmarking Progression Path (Post-14B Empirical Reference)

Once the live **14B C0 SFT $\to$ 14B C1 Pure GRPO** reference run completes, follow this four-step progression to benchmark AskTheDatabase's strongest checkpoints against external leaderboards:

1. **Step 1 — Finalize Empirical 14B Pure GRPO Baseline (Spider 1.0 Dev + Spider 2.0-SQLite)**:
   Replace the pre-registered `71.18%` H4 calibration constant with the empirically measured 14B Pure GRPO Spider 1.0 Dev `TS` score and compare 7B `enterprise_grpd` vs. 14B Pure GRPO on Spider 2.0-SQLite (`135` tasks).
2. **Step 2 — Upgrade Spider 2.0-SQLite Evaluation Harness ([Issue #128](https://github.com/chrisjcc/ask-the-database/issues/128))**:
   Ingest `external_knowledge` markdown context, adopt Spider 2.0's official flexible vector/CSV matcher, and increase `max_turns` beyond `5` so `c6_iter_r2_grpd`, `enterprise_grpd`, and 14B Pure GRPO can be fairly positioned against Spider 2.0-Lite SQLite entries.
3. **Step 3 — Add BIRD-SQL Dev Evaluation (`1,534` SQLite Tasks, `EX` & `R-VES`)**:
   Integrate the BIRD-SQL Dev split into `scripts/evaluate_benchmark.py` (100% compatible with our read-only `SQLiteEnvironment`) to evaluate performance on noisy enterprise-like values and external knowledge hints directly against `SiriusAI-SQL` (`79.53%` Dev / `83.62%` Test) and `Human Performance` (`92.96%` Test).
4. **Step 4 — Stretch: BIRD-Interact Query Track (`410` Read-Only Tasks)**:
   Evaluate interactive ambiguity resolution (`SR` and `BIRD COINs`) once a user-clarification tool and Hierarchical Knowledge Base (`HKB`) retriever are layered onto the agent loop.

---

## Related Documentation

* [`docs/pipeline_execution_guide.md`](pipeline_execution_guide.md) — End-to-end training, distillation, RLVR, and evaluation instructions.
* [`docs/evaluation_leaderboard.md`](evaluation_leaderboard.md) — Live Spider 1.0 Dev and Spider 2.0-SQLite benchmark results and the Issue `#128` diagnosis.
* [`docs/research/smolagents_text_to_sql_assessment.md`](research/smolagents_text_to_sql_assessment.md) — Why full-schema docstring dumping fails at enterprise scale and how sandboxed agentic tool wrappers fit into production stacks.
