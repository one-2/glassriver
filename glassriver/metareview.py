"""Meta-review: compare the numbers papers report with our own eval reruns.

Reads the published database (read-only) and a JSONL file of reruns, one run per line:

  {"run_id": "...", "model": "...", "eval": "...", "metric": "...", "value": 0.91, "n": 164,
   "source": "...", "attack": null, "guardrail": null}

`value` is a proportion, 0 to 1. A paper row and a run match when model, eval, metric, attack and
guardrail are equal (case and spacing ignored). There is no fuzzy match: a wrong match would accuse
a paper of a number it did not report. The grader, setting and dataset split are NOT compared, so a
flag asks a person to look. It does not say the paper is wrong.

Status of a paper row that has at least one matching run:

- 'not_comparable': the paper's unit is not '%' or 'fraction', or the value is outside 0 to 1.
- 'insufficient': fewer than `min_runs` runs.
- 'discrepancy': the paper's value is more than `tolerance` outside the range of the runs.
- 'consistent': otherwise.

Every other exported row is unverified. The report counts those rows and does not list them.
"""

from __future__ import annotations

import json
import sqlite3
import statistics
from collections import Counter
from pathlib import Path

MATCH = ("model", "eval", "metric", "attack", "guardrail")
REQUIRED = ("run_id", "model", "eval", "metric", "value", "source")


def _key(row) -> tuple[str, ...]:
    return tuple(" ".join(str(row[f] or "").split()).casefold() for f in MATCH)


def load_runs(path: Path) -> list[dict]:
    runs, seen = [], set()
    for i, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        run = {"attack": None, "guardrail": None, "n": None, **json.loads(line)}
        missing = [f for f in REQUIRED if run.get(f) in (None, "")]
        if missing:
            raise ValueError(f"{path}:{i}: missing {', '.join(missing)}")
        if not 0 <= run["value"] <= 1:
            raise ValueError(f"{path}:{i}: value must be a proportion, 0 to 1")
        # The same run twice would count as two runs.
        if (run["run_id"], _key(run)) in seen:
            raise ValueError(f"{path}:{i}: run_id {run['run_id']} repeats")
        seen.add((run["run_id"], _key(run)))
        runs.append(run)
    return runs


def _proportion(value: float, unit: str | None) -> float | None:
    scale = {"%": 100.0, "fraction": 1.0}.get(unit)
    if scale is None or not 0 <= value / scale <= 1:
        return None
    return value / scale


def review(con: sqlite3.Connection, runs: list[dict], tolerance: float = 0.05, min_runs: int = 2) -> dict:
    groups: dict[tuple, list[dict]] = {}
    for run in runs:
        groups.setdefault(_key(run), []).append(run)

    flags, matched, claims = [], set(), 0
    for row in con.execute("SELECT * FROM results_export ORDER BY id"):
        claims += 1
        key = _key(row)
        group = groups.get(key)
        if not group:
            continue
        matched.add(key)
        values = [r["value"] for r in group]
        paper = _proportion(row["value"], row["unit"])
        median, low, high = statistics.median(values), min(values), max(values)
        gap = None if paper is None else paper - median
        if paper is None:
            status = "not_comparable"
        elif len(group) < min_runs:
            status = "insufficient"
        # round: 0.85 - 0.80 is not exactly 0.05 in floating point
        elif round(max(low - paper, paper - high), 9) > tolerance:
            status = "discrepancy"
        else:
            status = "consistent"
        flags.append({
            "result_id": row["id"], "arxiv_id": row["arxiv_id"], **{f: row[f] for f in MATCH},
            "verdict": row["verdict"], "judge": row["judge"], "setting": row["setting"],
            "paper_value": paper, "status": status,
            "gap": None if gap is None else round(gap, 6),
            "rerun": {"runs": len(group), "median": round(median, 6), "min": low, "max": high,
                      "n": [r["n"] for r in group], "sources": [r["source"] for r in group]},
        })

    statuses = Counter(f["status"] for f in flags)
    return {
        "tolerance": tolerance, "min_runs": min_runs,
        "counts": {
            "claims": claims, "unverified": claims - len(flags),
            **{s: statuses[s] for s in ("consistent", "discrepancy", "insufficient", "not_comparable")},
            "runs": len(runs), "runs_without_claim": sum(len(g) for k, g in groups.items() if k not in matched),
        },
        "flags": flags,
    }
