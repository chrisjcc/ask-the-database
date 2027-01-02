"""Spider 2.0-SQLite benchmark data preprocessor and task extractor (135 tasks)."""

import json
import logging
import os
import re
import urllib.request
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SPIDER2_LITE_UPSTREAM_URL = (
    "https://raw.githubusercontent.com/xlang-ai/Spider2/main/spider2-lite/spider2-lite.jsonl"
)


def fetch_upstream_jsonl(target_path: Path) -> None:
    """Download spider2-lite.jsonl from upstream repository."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading spider2-lite.jsonl from %s...", SPIDER2_LITE_UPSTREAM_URL)
    urllib.request.urlretrieve(SPIDER2_LITE_UPSTREAM_URL, target_path)
    logger.info("Saved upstream benchmark definitions to '%s'", target_path)


def resolve_gold_paths(instance_id: str, gold_dir: Path) -> list[Path]:
    """Find all matching gold CSV files for instance_id (e.g., local002_a.csv, local002_b.csv)."""
    if not gold_dir.exists():
        return []
    base_path = gold_dir / f"{instance_id}.csv"
    if base_path.exists():
        return [base_path]

    pattern = re.compile(rf"^{re.escape(instance_id)}(_[a-z])?\.csv$")
    csv_files = sorted(gold_dir / f for f in os.listdir(gold_dir) if pattern.match(f))
    return csv_files


DEFAULT_MAX_DOC_CHARS = 4000


def resolve_external_knowledge_doc(
    doc_name: str,
    documents_dir: Path | None,
    max_doc_chars: int = DEFAULT_MAX_DOC_CHARS,
) -> str | None:
    """Locate and read a bounded external knowledge markdown document.

    Prevents directory traversal by matching only the basename inside ``documents_dir``.
    Returns ``None`` if the document cannot be found or read.
    """
    if not doc_name or documents_dir is None or not documents_dir.exists():
        return None

    safe_name = Path(str(doc_name).strip()).name
    if not safe_name:
        return None

    candidates = [
        documents_dir / safe_name,
        documents_dir / f"{safe_name}.md"
        if not safe_name.endswith(".md")
        else documents_dir / safe_name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            try:
                text = candidate.read_text(encoding="utf-8").strip()
            except Exception as exc:
                logger.warning("Failed to read external knowledge doc '%s': %s", candidate, exc)
                return None
            if max_doc_chars > 0 and len(text) > max_doc_chars:
                marker = "\n\n[... external knowledge truncated ...]"
                keep = max(0, max_doc_chars - len(marker))
                text = text[:keep].rstrip() + marker
            return text
    return None


def load_eval_metadata_map(eval_meta_file: Path | None) -> dict[str, dict[str, Any]]:
    """Load optional Spider 2.0 evaluation metadata (``condition_cols``, ``ignore_order``)."""
    meta_map: dict[str, dict[str, Any]] = {}
    if eval_meta_file is None or not eval_meta_file.exists():
        return meta_map
    try:
        with open(eval_meta_file, encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped.startswith("{"):
                    continue
                entry = json.loads(stripped)
                inst_id = str(entry.get("instance_id", ""))
                if inst_id:
                    meta_map[inst_id] = {
                        "condition_cols": entry.get("condition_cols"),
                        "ignore_order": bool(entry.get("ignore_order", True)),
                    }
    except Exception as exc:
        logger.warning("Could not parse eval metadata file '%s': %s", eval_meta_file, exc)
    return meta_map


def resolve_db_path(db_name: str, db_dir: Path) -> Path:
    """Search for database file across common naming patterns."""
    candidates = [
        db_dir / f"{db_name}.sqlite",
        db_dir / f"{db_name.lower()}.sqlite",
        db_dir / db_name / f"{db_name}.sqlite",
        Path("data/databases/spider2_dbt") / db_name / f"{db_name}.sqlite",
    ]
    for c in candidates:
        if c.exists():
            return c
    return db_dir / f"{db_name}.sqlite"


class Spider2SQLitePreprocessor:
    """Extracts, formats, and validates the 135 SQLite tasks from Spider 2.0-Lite."""

    def __init__(
        self,
        db_dir: str | Path,
        gold_dir: str | Path,
        documents_dir: str | Path | None = None,
        max_doc_chars: int = DEFAULT_MAX_DOC_CHARS,
        eval_meta_file: str | Path | None = None,
    ) -> None:
        self.db_dir = Path(db_dir)
        self.gold_dir = Path(gold_dir)
        self.documents_dir = Path(documents_dir) if documents_dir is not None else None
        self.max_doc_chars = max_doc_chars
        self.eval_meta_file = Path(eval_meta_file) if eval_meta_file is not None else None

    def extract_tasks(
        self,
        source_file: str | Path,
        allow_download: bool = True,
    ) -> list[dict[str, Any]]:
        """Extract and format the 135 local SQLite tasks from a spider2-lite.jsonl source."""
        src = Path(source_file)
        if not src.exists():
            if allow_download:
                try:
                    fetch_upstream_jsonl(src)
                except Exception as e:
                    raise FileNotFoundError(
                        f"Source file '{src}' does not exist and download failed: {e}"
                    ) from e
            else:
                raise FileNotFoundError(f"Source file '{src}' does not exist: {src}")

        # Auto-discover sibling resource/documents or documents directory when not explicitly set
        effective_docs_dir = self.documents_dir
        if effective_docs_dir is None:
            for candidate in (
                src.parent / "documents",
                src.parent / "resource" / "documents",
            ):
                if candidate.exists():
                    effective_docs_dir = candidate
                    break

        effective_meta_file = self.eval_meta_file
        if effective_meta_file is None:
            sibling_meta = src.parent / "spider2-lite_eval.jsonl"
            if sibling_meta.exists():
                effective_meta_file = sibling_meta
        eval_meta_map = load_eval_metadata_map(effective_meta_file)

        # Check for local-map.jsonl inside db_dir
        local_map: dict[str, str] = {}
        map_path = self.db_dir / "local-map.jsonl"
        if map_path.exists():
            try:
                local_map = json.loads(map_path.read_text(encoding="utf-8"))
            except Exception as e:
                logger.warning("Could not parse %s: %s", map_path, e)

        tasks: list[dict[str, Any]] = []
        with open(src, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                entry = json.loads(line)
                instance_id = str(entry.get("instance_id", ""))
                # The 135 SQLite tasks in Spider 2.0-Lite are prefixed with 'local'
                if not instance_id.startswith("local") and entry.get("db_type") != "sqlite":
                    continue

                db_name = str(entry.get("db", ""))
                if not db_name and instance_id in local_map:
                    db_name = local_map[instance_id]

                question = str(entry.get("question", "")).strip()
                ext_knowledge = entry.get("external_knowledge")
                doc_loaded = False
                if ext_knowledge:
                    doc_text = resolve_external_knowledge_doc(
                        str(ext_knowledge),
                        effective_docs_dir,
                        max_doc_chars=self.max_doc_chars,
                    )
                    if doc_text:
                        prompt_text = (
                            f"{question}\n\nExternal Knowledge ({ext_knowledge}):\n{doc_text}"
                        )
                        doc_loaded = True
                    else:
                        prompt_text = f"{question} (Context note: Refer to {ext_knowledge})"
                else:
                    prompt_text = question

                db_path = resolve_db_path(db_name, self.db_dir)
                gold_paths = resolve_gold_paths(instance_id, self.gold_dir)
                gold_csv_paths = [str(p) for p in gold_paths]
                meta = eval_meta_map.get(instance_id, {})

                tasks.append(
                    {
                        "instance_id": instance_id,
                        "question": prompt_text,
                        "db_id": db_name,
                        "db_path": str(db_path),
                        "gold_csv_paths": gold_csv_paths,
                        "gold_csv_path": gold_csv_paths[0] if gold_csv_paths else None,
                        "gold_sql": "SELECT 1;",
                        "benchmark": "spider2_sqlite",
                        "external_knowledge_file": str(ext_knowledge) if ext_knowledge else None,
                        "external_knowledge_loaded": doc_loaded,
                        "condition_cols": entry.get("condition_cols", meta.get("condition_cols")),
                        "ignore_order": bool(
                            entry.get("ignore_order", meta.get("ignore_order", True))
                        ),
                    }
                )

        return tasks

    def process_and_save(
        self,
        source_file: str | Path,
        output_file: str | Path,
        allow_download: bool = True,
    ) -> list[dict[str, Any]]:
        """Extract tasks and save them to a target JSONL file."""
        tasks = self.extract_tasks(source_file, allow_download=allow_download)
        out = Path(output_file)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            for t in tasks:
                f.write(json.dumps(t) + "\n")

        logger.info("============================================================")
        logger.info("SPIDER 2.0-SQLITE BENCHMARK PREPARATION SUMMARY")
        logger.info("============================================================")
        logger.info("Total SQLite tasks processed : %d", len(tasks))
        logger.info("Saved to                     : %s", out)
        existing_dbs = sum(1 for t in tasks if Path(t["db_path"]).exists())
        existing_gold = sum(
            1 for t in tasks if t["gold_csv_path"] and Path(t["gold_csv_path"]).exists()
        )
        ext_refs = sum(1 for t in tasks if t.get("external_knowledge_file"))
        ext_loaded = sum(1 for t in tasks if t.get("external_knowledge_loaded"))
        logger.info("Databases present on disk    : %d / %d", existing_dbs, len(tasks))
        logger.info("Gold CSVs present on disk    : %d / %d", existing_gold, len(tasks))
        logger.info("External knowledge injected  : %d / %d referenced", ext_loaded, ext_refs)
        logger.info("============================================================")
        return tasks


def prepare_spider2_sqlite_tasks(
    source_file: Path,
    db_dir: Path,
    gold_dir: Path,
    output_file: Path,
    allow_download: bool = True,
    documents_dir: Path | None = None,
    max_doc_chars: int = DEFAULT_MAX_DOC_CHARS,
    eval_meta_file: Path | None = None,
) -> list[dict[str, Any]]:
    """Functional convenience wrapper for Spider2SQLitePreprocessor."""
    preprocessor = Spider2SQLitePreprocessor(
        db_dir=db_dir,
        gold_dir=gold_dir,
        documents_dir=documents_dir,
        max_doc_chars=max_doc_chars,
        eval_meta_file=eval_meta_file,
    )
    return preprocessor.process_and_save(
        source_file=source_file,
        output_file=output_file,
        allow_download=allow_download,
    )
