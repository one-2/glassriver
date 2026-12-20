"""Provenance of a result: where in the source its number came from.

Three kinds of fields sit next to each row in `results`:

- `source_quote_sha256`: SHA-256 of the UTF-8 bytes of `source_quote`. Anyone can recompute it from
  the row. `source_chunk_sha256` is the same hash of the whole excerpt the extractor read. Anyone who
  re-parses the paper with the same code can compare it.
- `table_id`, `table_row`, `table_col`: the table cell. `table_id` is the excerpt ref ("Table 3",
  "Table 3 part 2"; "Table 3#2" for subtable 2 of a float). `table_row` and `table_col` count from 0
  in the parsed grid: `table_row` over the body rows of that grid (inside one excerpt part), `table_col`
  over the `Columns:` line, where 0 is the row-header column. They are NULL when the excerpt is not a
  parsed grid, or when the cell is not unique in it.
- `cited_vs_original`: 'original' when this paper measured the number, 'cited' when it repeats a
  number from other work, NULL when not known. The extract stage drops rows that the model flag or
  the citation filter mark as cited, so a row it stores is 'original'.

This module reads text. It parses no LaTeX or HTML.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3

CITED_VS_ORIGINAL = ("original", "cited")


def sha256(text: str | None) -> str | None:
    """Hex SHA-256 of the UTF-8 bytes of `text`; None for None. The empty string has a hash."""
    return None if text is None else hashlib.sha256(text.encode("utf-8")).hexdigest()


def _norm(s: str) -> str:
    return " ".join(s.split())


def _columns(line: str) -> list[str]:
    return line[len("Columns:"):].strip().split(" | ")


def locate_cell(chunk_text: str, ref: str, value_text: str, quote: str) -> tuple[str, int | None, int | None]:
    """Return (table_id, row, col) of the cell that holds `value_text`, for a table excerpt.

    `quote` is the stored `source_quote`: the grid line that holds the number, whitespace-normalised.
    Row and col are None unless exactly one cell of the grid matches.
    """
    table_id, row = ref, -1
    cols: list[str] = []
    hits: list[tuple[str, int, int | None]] = []  # (table_id, row, col)
    for raw in (chunk_text or "").split("\n"):
        line = _norm(raw)
        sub = re.match(r"\[Subtable (\d+)\]", line)
        if sub:  # a split part repeats its subtable line, so read the number, do not count
            table_id, row, cols = f"{ref}#{sub.group(1)}", -1, []
        elif line.startswith("Columns:"):
            cols = _columns(line)
        elif line == "Rows:":
            row = -1
        elif raw.startswith("- ") and cols:
            row += 1
            if quote and quote in line:
                hits.append((table_id, row, _cell_col(line, cols, value_text)))
    if len({(h[0], h[1]) for h in hits}) == 1:
        t, r, c = hits[0]
        return t, r, c
    # Unparsed or ambiguous: name the table when the whole excerpt is one table, give no cell.
    return (hits[0][0] if hits and len({h[0] for h in hits}) == 1 else ref), None, None


def _cell_col(line: str, cols: list[str], value_text: str) -> int | None:
    """The column whose `<header>: <value_text>` closes the grid line, or is followed by ' | '."""
    value = _norm(value_text)
    if not value:
        return None
    if len(cols) == 1:
        return 0 if line == f"- {cols[0]}: {value}" else None
    found = [
        c for c in range(1, len(cols))
        if (f" | {cols[c]}: {value}" in line and (line.endswith(f" | {cols[c]}: {value}")
                                                or f" | {cols[c]}: {value} | " in line))
    ]
    return found[0] if len(found) == 1 else None


def fields(chunk: dict, quote: str, value_text: str, cited: bool = False) -> dict:
    """The provenance columns for one extracted row, from its chunk and quote."""
    out = {
        "source_quote_sha256": sha256(quote),
        "source_chunk_sha256": sha256(chunk.get("text")),
        "table_id": None, "table_row": None, "table_col": None,
        "cited_vs_original": "cited" if cited else "original",
    }
    if chunk.get("kind") == "table":
        out["table_id"], out["table_row"], out["table_col"] = locate_cell(
            chunk.get("text") or "", chunk["ref"], value_text, quote
        )
    return out


def backfill(con: sqlite3.Connection) -> int:
    """Fill what the row itself determines for rows that predate the columns.

    Sets the quote hash and `table_id` (= `source_ref` of a table row). Leaves coordinates and
    `cited_vs_original` NULL: they need the excerpt, which the published database does not keep.
    Return the number of rows changed.
    """
    todo = con.execute(
        "SELECT id, source_kind, source_ref, source_quote FROM results WHERE source_quote_sha256 IS NULL"
    ).fetchall()
    if not todo:
        return 0  # no statement: an empty executemany still opens a write transaction
    con.executemany(
        "UPDATE results SET source_quote_sha256 = ?, table_id = COALESCE(table_id, ?) WHERE id = ?",
        [(sha256(r[3]), r[2] if r[1] == "table" else None, r[0]) for r in todo],
    )
    return len(todo)
