"""GB 23: one verdict per lead from the GB 23 gate files in this folder. No model, no network, no ledger write.

Precedence (also in gb23-gr66-manifest.json "precedence"): a row of the 2026-12-18 re-gate (gb23-gate-1218-*.jsonl, PR 172) wins over
the row of the same id in the GR 66 files (gb23-paper-release.jsonl, gb23-rest.jsonl, 2026-12-16). The old row stays in its file for the
record. A row with reason "unread" or "no-answer" is not a judgment: the lead is ungated, and it does not hide an older judged row."""
import json
from pathlib import Path

DIR = Path(__file__).resolve().parent
PRECEDENCE = ("gb23-gate-1218-paper-release.jsonl", "gb23-gate-1218-rest.jsonl", "gb23-paper-release.jsonl", "gb23-rest.jsonl")
NOT_JUDGED = ("unread", "no-answer")


def rows(name, folder=DIR):
    """The rows of one file. A line that is not a JSON object with an id is skipped."""
    out = []
    for line in (Path(folder) / name).read_bytes().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("id"), str):
            out.append(row)
    return out


def resolve(folder=DIR, order=PRECEDENCE):
    """{id: row with "source" = file name}. The first file in `order` that holds a judged row for the id wins.
    An id with no judged row in any file keeps its first row (reason unread or no-answer): that lead is ungated."""
    chosen = {}
    for name in order:
        for row in rows(name, folder):
            held = chosen.get(row["id"])
            if held is None or (held["reason"] in NOT_JUDGED and row["reason"] not in NOT_JUDGED):
                chosen[row["id"]] = {**row, "source": name}
    return chosen


def ungated(chosen):
    """Ids with no judged verdict."""
    return sorted(i for i, row in chosen.items() if row["reason"] in NOT_JUDGED)
