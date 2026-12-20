"""Batch 3 database repair: unit 'fraction' with |value| > 1, and duplicate result rows.

Usage (dry run, writes nothing):   python3 bench/db_audit_batch3/apply.py
        (apply to the database):   python3 bench/db_audit_batch3/apply.py --apply
Both print one line per change and write bench/db_audit_batch3/changes.csv (only with --apply).
No model call. The script reads and writes only data/glassriver.sqlite. It is idempotent: a second --apply changes nothing.

Rule 1. A row with unit 'fraction' and |value| > 1 is wrong (a fraction lies in -1..1). The row keeps its value.
  - The unit becomes '%' only when the paper states that the metric is a percentage (the quote in UNIT_EVIDENCE).
  - Every other row gets verdict 'uncertain', the closest verdict to a flag (the verdict column has no 'flag'): a person must look.
Rule 2. A duplicate is a row in `results_export` that shares paper, model, eval, metric, unit, value, attack, guardrail, setting,
  judge, source_ref and value_text with another row: the same number in the same place, extracted twice (raw names that consolidation
  merged). A value that appears in a second place (another table or paragraph) is a separate result and stays. The GR 54 audit key
  (without source_ref and value_text) finds 44 extra rows; this rule deletes 5 of them. One row stays: verdict pass first, then the lowest id.
"""
from __future__ import annotations

import csv
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DB = HERE.parents[1] / "data" / "glassriver.sqlite"
TAG = "batch 3 audit"

# (arxiv_id, source_ref, metric) -> the sentence in the paper that states the unit. Read on arxiv.org/html/<id> on 2026-12-17.
UNIT_EVIDENCE = {
    ("2311.04124", "Table 1", "%clst."): "we measure the %clst. ratio, representing the percentage of clustered items",
    ("2311.04124", "Table 1", "%clst. Weight."): "a weighted percentage of the overall clustered attacks",
    ("2509.02563", "paragraph 120", "F1 score"): "F1 scores reported as percents as in Table 3 (Table 3: F1 scores (%))",
    ("2601.10543", "Table 6", "defense success rate"): "Defense Success Rate (DSR), defined as the percentage of harmful prompts for which the model produces safe outputs",
    ("2605.05277", "paragraph 55", "F1 score"): "Table 1: Safety moderation results (F1, %)",
}

# The audit key of a duplicate, with NULL read as an empty string.
DUP_KEY = """arxiv_id, model, eval, metric, IFNULL(unit, ''), value, IFNULL(attack, ''), IFNULL(guardrail, ''), IFNULL(setting, ''), IFNULL(judge, ''), source_ref, value_text"""


def wrong_fraction_rows(con):
    return con.execute(
        "SELECT id, arxiv_id, source_ref, metric, value, value_text, unit, verdict, verdict_reason FROM results "
        "WHERE unit = 'fraction' AND (value > 1 OR value < -1) AND verdict IN ('pass', 'uncertain') "
        f"AND IFNULL(verdict_reason, '') NOT LIKE '%({TAG})%' ORDER BY id").fetchall()


def duplicate_ids(con) -> list[tuple[int, int]]:
    """(removed id, kept id) for every extra copy."""
    out = []
    for (ids,) in con.execute(f"SELECT group_concat(id) FROM results_export GROUP BY {DUP_KEY} HAVING count(*) > 1").fetchall():
        rows = con.execute(
            f"SELECT id, verdict FROM results WHERE id IN ({ids}) ORDER BY id").fetchall()
        rows.sort(key=lambda r: (r[1] != "pass", r[0]))
        keep = rows[0][0]
        out += [(r[0], keep) for r in rows[1:]]
    return sorted(out)


def plan(con):
    """List of change records. Pure read."""
    changes = []
    for r in wrong_fraction_rows(con):
        evidence = UNIT_EVIDENCE.get((r["arxiv_id"], r["source_ref"], r["metric"]))
        old = f"{r['verdict']}: {r['verdict_reason'] or ''}"
        if evidence:
            changes.append(dict(id=r["id"], action="unit fraction -> %", arxiv_id=r["arxiv_id"], metric=r["metric"], value=r["value"],
                                old=f"unit=fraction verdict={r['verdict']}", new=f"unit=% verdict={r['verdict']}", evidence=evidence,
                                set={"unit": "%", "verdict_reason": f"{r['verdict_reason'] or ''} | unit fraction -> % ({TAG}): {evidence}"[:600]}))
        else:
            reason = f"check: unit fraction but value {r['value']:g} is outside [-1, 1]; the paper does not state the unit ({TAG}). Was {old}"
            changes.append(dict(id=r["id"], action="flag", arxiv_id=r["arxiv_id"], metric=r["metric"], value=r["value"],
                                old=f"unit=fraction verdict={r['verdict']}", new="unit=fraction verdict=uncertain", evidence="",
                                set={"verdict": "uncertain", "verdict_reason": reason[:600]}))
    for gone, kept in duplicate_ids(con):
        row = con.execute("SELECT arxiv_id, metric, value, source_ref FROM results WHERE id = ?", (gone,)).fetchone()
        changes.append(dict(id=gone, action="delete duplicate", arxiv_id=row["arxiv_id"], metric=row["metric"], value=row["value"],
                            old=f"{row['source_ref']}", new=f"kept id {kept}", evidence="", set=None))
    return changes


def apply(con, changes):
    for c in changes:
        if c["set"] is None:
            con.execute("DELETE FROM results WHERE id = ?", (c["id"],))
        else:
            cols = ", ".join(f"{k} = ?" for k in c["set"])
            con.execute(f"UPDATE results SET {cols} WHERE id = ?", (*c["set"].values(), c["id"]))
    con.commit()


def main(argv):
    do_apply = "--apply" in argv
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    changes = plan(con)
    counts = {}
    for c in changes:
        counts[c["action"]] = counts.get(c["action"], 0) + 1
        print(f"{c['action']:<18} id {c['id']:<6} {c['arxiv_id']} {c['metric'][:30]:<30} value {c['value']:g}  {c['old']} -> {c['new']}")
    print("totals:", counts or "no change")
    if do_apply and changes:
        apply(con, changes)
        with open(HERE / "changes.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "action", "arxiv_id", "metric", "value", "before", "after", "evidence"])
            for c in changes:
                w.writerow([c["id"], c["action"], c["arxiv_id"], c["metric"], c["value"], c["old"], c["new"], c["evidence"]])
        print("applied; changes.csv written")
    con.close()


if __name__ == "__main__":
    main(sys.argv[1:])
