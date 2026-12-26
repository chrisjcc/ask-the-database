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

## Related Documentation

* [`docs/pipeline_execution_guide.md`](pipeline_execution_guide.md) — End-to-end training, distillation, RLVR, and evaluation instructions.
* [`docs/evaluation_leaderboard.md`](evaluation_leaderboard.md) — Live Spider 1.0 Dev and Spider 2.0-SQLite benchmark results and the Issue `#128` diagnosis.
* [`docs/research/smolagents_text_to_sql_assessment.md`](research/smolagents_text_to_sql_assessment.md) — Why full-schema docstring dumping fails at enterprise scale and how sandboxed agentic tool wrappers fit into production stacks.
