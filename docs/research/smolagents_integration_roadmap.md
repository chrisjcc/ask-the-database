# Implementation Roadmap: Selective `smolagents` Ecosystem Integration (Epic #136)

**Parent Epic Issue**: [#136](https://github.com/chrisjcc/ask-the-database/issues/136)  
**Epic Branch**: `epic/smolagents-ecosystem-integration` $\rightarrow$ `main`  
**Source Assessment**: [`docs/research/smolagents_text_to_sql_assessment.md`](smolagents_text_to_sql_assessment.md)

---

## 1. Strict Sequential Integration Governance

Each prioritized idea is developed on its own dedicated feature branch and submitted via an independent PR targeting `epic/smolagents-ecosystem-integration`.

1. **No Automatic Merges**: No child PR may be merged into `epic/smolagents-ecosystem-integration` (and the Epic PR may not be merged into `main`) without explicit user testing and approval.
2. **Sequential Dependency Chain**:
   - **Stage 1 (Idea 1 — [#137](https://github.com/chrisjcc/ask-the-database/issues/137))**: Implement, verify, open PR (`feat/smolagents-safe-tool-wrapper` $\rightarrow$ `epic/smolagents-ecosystem-integration`), and pause for user testing & merge approval.
   - **Stage 2 (Idea 2 — [#138](https://github.com/chrisjcc/ask-the-database/issues/138))**: Begins only after Stage 1 is approved and merged onto `epic/smolagents-ecosystem-integration`.
   - **Stage 3 (Idea 3 — [#139](https://github.com/chrisjcc/ask-the-database/issues/139))**: Begins only after Stage 2 is approved and merged onto `epic/smolagents-ecosystem-integration`.

---

## 2. Tracking Matrix

| Priority | Child Issue | Feature Branch | Scope & Primary Deliverables | Acceptance Gate |
| :---: | :--- | :--- | :--- | :--- |
| **1** | [#137](https://github.com/chrisjcc/ask-the-database/issues/137) | `feat/smolagents-safe-tool-wrapper` | Optional `smolagents`-compatible safe tool wrapper (`src/ask_the_database/agent/smolagents_wrapper.py`) backed by `DatabaseToolRegistry`, `scripts/evaluate_smolagents_baseline.py`, `Makefile` target, `[smolagents]` extra, unit tests | Zero schema-dumping in docstrings, AST write-blocking verified, `ruff` + `mypy` + full `pytest` + `35/35` smoke gate pass |
| **2** | [#138](https://github.com/chrisjcc/ask-the-database/issues/138) | `feat/sqlalchemy-readonly-inspector` | Optional read-only `SQLAlchemyEnvironment` (`sqlalchemy.inspect(engine)`) with `sqlglot` dialect-aware AST safety guard, timeout, and row caps | Verified across SQLite & DuckDB SQLAlchemy URIs; write statements rejected; zero regression on `SQLiteEnvironment` |
| **3** | [#139](https://github.com/chrisjcc/ask-the-database/issues/139) | `feat/hf-inference-api-demo-fallback` | Optional serverless `huggingface_hub.InferenceClient` backend + Streamlit selector in `app/app.py` for zero-GPU Spaces | Mocked remote chat/tool-loop unit tests pass; local PyTorch/PEFT path unchanged; graceful offline fallback |

---

## 3. Non-Negotiable Architecture & Safety Invariants

1. **Core Training Pipeline Unchanged**: `ActionMaskGenerator` and the structured XML 4-tool protocol (`inspect_schema`, `sample_data`, `execute_sql`, `final_answer`) remain untouched across SFT, GRPO, OPDVR, and GRPD training.
2. **Progressive Zero-Knowledge Discovery**: Student-facing tool descriptions never dump full table schemas or column lists. Privileged DDL belongs exclusively to `PrivilegedSchemaTeacher` during training.
3. **Production Sandbox Everywhere**: Every execution path enforces read-only isolation, `sqlglot` AST mutation rejection (`DROP`, `DELETE`, `INSERT`, `UPDATE`, `ALTER`, `CREATE`, `ATTACH`), execution timeouts, and row caps.
