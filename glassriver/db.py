"""Open the published and working databases, schemas applied."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from . import provenance

HERE = Path(__file__).resolve().parent


def _open(path: Path, schema: str) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=120)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript((HERE / schema).read_text())
    return con


# Columns added after the first release. A database made earlier gets them on open.
ADDED_COLUMNS = {
    "results": {"interp_raw": "TEXT", "layer": "TEXT", "extract_lineage": "TEXT", "judge_lineage": "TEXT",
                "source_quote_sha256": "TEXT", "source_chunk_sha256": "TEXT", "table_id": "TEXT",
                "table_row": "INTEGER", "table_col": "INTEGER",
                "cited_vs_original": "TEXT CHECK (cited_vs_original IN ('original','cited'))"},
    "merge_decisions": {"lineage_id": "TEXT"},
    "processed": {"lineage_id": "TEXT"},
    "card_links": {"lineage_id": "TEXT"},
}
WORK_ADDED_COLUMNS = {"corpus": {"gate_lineage": "TEXT", "extract_lineage": "TEXT"},
                      "chunks": {"extracted": "INTEGER"}}


def _add_columns(con: sqlite3.Connection, added: dict[str, dict[str, str]]) -> None:
    for table, cols in added.items():
        have = {r["name"] for r in con.execute(f"PRAGMA table_info({table})")}
        for col, typ in cols.items():
            if col not in have:
                con.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")


def published(cfg: dict) -> sqlite3.Connection:
    con = _open(cfg["db"], "schema.sql")
    _add_columns(con, ADDED_COLUMNS)
    if provenance.backfill(con):
        con.commit()
    return con


def readonly(cfg: dict) -> sqlite3.Connection:
    """The published database, for queries: applies no schema, changes no byte."""
    con = sqlite3.connect(Path(cfg["db"]).resolve().as_uri() + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def work(cfg: dict) -> sqlite3.Connection:
    con = _open(cfg["work_db"], "work.sql")
    _add_columns(con, WORK_ADDED_COLUMNS)
    con.execute("PRAGMA journal_mode = WAL")
    return con


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
