"""Score GB 52 method runs against the n=150 gate labels.

A labelled cell is one of the 150 rows of eval/gb52_gate/samples/rows_to_label.jsonl. For each run, the row that
the run passes for the same cell is found: same chunk, same printed number, same table cell when both rows locate
one (provenance.locate_cell), then the closest names. That row keeps the gate label when its label fields equal
the labelled row's fields. Otherwise its label comes from eval/gb52_method/labels.jsonl (new labels, same rubric).

  python3 eval/gb52_method/score.py runs/control-r1 runs/roles-r1 ...      print the table
  python3 eval/gb52_method/score.py --emit to_label.jsonl runs/...          write the rows that need a label
  --extra N: also sample N passed rows per run that match no labelled cell (seed 52) and score them apart.
  --split test: score against the held-out cells of eval/heldout183 (GR 183) instead of the n=150 dev cells. New
      labels for that split go to labels_test.jsonl (not labels.jsonl).
  --gate-table T / --gate-cell T: hold the rows whose agree_table / agree_cell (run.py --agree) is below T, then score.
  --curve table|cell: the precision and coverage curve of the agreement gate over the runs (pooled, per run, with
      Wilson 95% and a cell-clustered bootstrap). --choose (dev split only) prints the threshold that the rule picks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from glassriver import extract, provenance, verify

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agreement  # noqa: E402  (M4, GR 181)
HELDOUT = ROOT / "eval" / "heldout183"
POOL_TEST = HERE / "labels_test.jsonl"
SAMPLE = ROOT / "eval" / "gb52_gate" / "samples" / "rows_to_label.jsonl"
GATE_LABELS = ROOT / "eval" / "gb52_gate" / "precision_labels.jsonl"
POOL = HERE / "labels.jsonl"
LABEL_FIELDS = ("model_raw", "eval_raw", "attack_raw", "guardrail_raw", "interp_raw", "layer", "metric",
                "value_text", "unit", "higher_is_better", "judge", "setting", "self_reported")
CODES = ("OK", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "U")


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def norm(v) -> str:
    if v is None:
        return ""
    s = " ".join(str(v).lower().split())
    return "" if s in ("null", "none", "n/a") else s


def number(vt) -> str:
    """The printed number as a canonical string ("77.30%" and "77.3" give "77.3"); "" if none."""
    n = verify.parse_number(verify.detex(str(vt or "")))
    return "" if n is None else repr(round(n, 9))


def fieldkey(row: dict) -> tuple:
    return tuple(number(row.get(k)) if k == "value_text" else norm(row.get(k)) for k in LABEL_FIELDS)


def poolkey(arxiv_id: str, ref: str, row: dict) -> str:
    return hashlib.sha1(json.dumps([arxiv_id, ref, fieldkey(row)]).encode()).hexdigest()[:16]


def toks(s) -> set[str]:
    return {t for t in "".join(ch if ch.isalnum() else " " for ch in norm(s)).split() if len(t) > 1}


def sim(a: dict, b: dict) -> float:
    """Name similarity of two rows: Jaccard over model, eval, attack, guardrail and setting tokens."""
    score = 0.0
    for k, w in (("model_raw", 3), ("eval_raw", 2), ("attack_raw", 1), ("guardrail_raw", 1), ("setting", 1)):
        x, y = toks(a.get(k)), toks(b.get(k))
        score += w * (len(x & y) / len(x | y) if x | y else 1.0)
    return score


def cell_of(chunk: dict, row: dict):
    """(table_row, table_col) of a table row, or None when the code cannot place it."""
    if chunk["kind"] != "table":
        return None
    vt = extract._clean(row.get("value_text")) or ""
    quote = extract.derive_quote(chunk["text"], vt, row.get("model_raw") or "")
    p = provenance.fields(chunk, quote, vt)
    return (p["table_row"], p["table_col"]) if p["table_row"] is not None and p["table_col"] is not None else None


def load_sample() -> list[dict]:
    labels = {}
    for line in GATE_LABELS.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            labels[d["id"]] = d
    out = []
    for line in SAMPLE.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        chunk = {"arxiv_id": r["arxiv_id"], "ref": r["chunk_ref"], "kind": r["chunk_kind"], "text": r["chunk_text"],
                 "title": r["title"], "abstract": r["abstract"]}
        out.append({"id": r["id"], "chunk": chunk, "row": r["row"], "label": labels[r["id"]]["label"],
                    "cell": cell_of(chunk, r["row"])})
    return out


def load_heldout() -> list[dict]:
    """The held-out cells (eval/heldout183, GR 183) in the shape of load_sample(). The label of a cell is the
    production label: labeller A, else B, and the redo label over both. A cell with no chunk text is left out."""
    labels: dict[int, dict] = {}
    for name in ("labels_B.jsonl", "labels_A.jsonl", "labels_redo.jsonl"):  # later files win
        f = HELDOUT / name
        if f.exists():
            for line in f.read_text().splitlines():
                if line.strip():
                    d = json.loads(line)
                    labels[int(d["id"])] = d
    out = []
    for line in (HELDOUT / "cells.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not r.get("chunk_text") or int(r["id"]) not in labels:
            continue
        chunk = {"arxiv_id": r["arxiv_id"], "ref": r["chunk_ref"], "kind": r["chunk_kind"], "text": r["chunk_text"],
                 "title": r["title"], "abstract": r["abstract"]}
        out.append({"id": int(r["id"]), "chunk": chunk, "row": r["row"], "label": labels[int(r["id"])]["label"],
                    "cell": cell_of(chunk, r["row"])})
    return out


def units_for_run(sample: list[dict], rows: list[dict], pool: dict, run: str, split: str) -> list[dict]:
    """One unit per labelled cell of a run, for agreement.curve: kept (a passed row matches the cell), its label
    (None when kept and unlabelled), and the table and cell scores of that row (None when it has none)."""
    out = []
    for i, (s, m) in enumerate(zip(sample, match(sample, rows))):
        kept = m["status"] == "kept"
        r = m["row"] if kept else None
        out.append({"run": run, "cell": s["id"], "split": split, "kept": kept,
                    "label": label_of(s, r, pool) if kept else None,
                    "tscore": r.get("agree_table") if r else None, "cscore": r.get("agree_cell") if r else None})
    return out


def load_pool(path: Path = POOL) -> dict[str, dict]:
    pool = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                pool[d["key"]] = d
    return pool


def load_run(d: Path) -> list[dict]:
    """The rows of a run directory (rows.jsonl), or of a rows file given as the path (rows_first_pass.jsonl)."""
    f = d if d.suffix == ".jsonl" else d / "rows.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()]


def match(sample: list[dict], rows: list[dict]) -> list[dict]:
    """One result per labelled cell: status 'kept' (with the run's passed row), 'rejected' (the run has the
    number but does not pass it) or 'missing'. A run row is used for at most one labelled cell."""
    chunks = {(s["chunk"]["arxiv_id"], s["chunk"]["ref"]): s["chunk"] for s in sample}
    by_chunk: dict[tuple, list[dict]] = {}
    for r in rows:
        by_chunk.setdefault((r["arxiv_id"], r["source_ref"]), []).append(r)
    pairs = []
    for si, s in enumerate(sample):
        k = (s["chunk"]["arxiv_id"], s["chunk"]["ref"])
        num = number(s["row"]["value_text"])
        for r in by_chunk.get(k, []):
            if number(r["value_text"]) != num:
                continue
            rc = cell_of(chunks[k], r)
            if s["cell"] is not None and rc is not None and rc != s["cell"]:
                continue
            pairs.append((bool(r.get("final_pass")), sim(s["row"], r), si, r["id"], r))
    pairs.sort(key=lambda p: (p[0], p[1]), reverse=True)
    used, out = set(), {}
    for passed, _, si, rid, r in pairs:
        if si in out or rid in used:
            continue
        if passed:
            used.add(rid)
            out[si] = {"status": "kept", "row": r}
        else:
            out[si] = {"status": "rejected", "row": r}
    return [out.get(i, {"status": "missing", "row": None}) for i in range(len(sample))]


def label_of(s: dict, r: dict, pool: dict) -> str | None:
    if fieldkey(r) == fieldkey(s["row"]):
        return s["label"]
    d = pool.get(poolkey(s["chunk"]["arxiv_id"], s["chunk"]["ref"], r))
    return d["label"] if d else None


def extra_rows(sample, rows, matched, n, seed=52):
    used = {m["row"]["id"] for m in matched if m["status"] == "kept"}
    rest = [r for r in rows if r.get("final_pass") and r["id"] not in used]
    rest.sort(key=lambda r: r["id"])
    return random.Random(seed).sample(rest, min(n, len(rest)))


def score_run(sample, rows, pool, n_extra=0):
    matched = match(sample, rows)
    res = {"cells": len(sample), "kept": 0, "rejected": 0, "missing": 0, "labels": Counter(), "unlabelled": 0,
           "inherited": 0, "transitions": Counter(), "final_pass_rows": sum(1 for r in rows if r.get("final_pass")),
           "rows": len(rows)}
    todo = []
    for s, m in zip(sample, matched):
        old = "OK" if s["label"] == "OK" else "err"
        res[m["status"]] += 1
        if m["status"] != "kept":
            res["transitions"][(s["label"], "dropped")] += 1
            continue
        lab = label_of(s, m["row"], pool)
        if lab is None:
            res["unlabelled"] += 1
            todo.append((s["chunk"], m["row"]))
            res["transitions"][(s["label"], "?")] += 1
            continue
        res["inherited"] += fieldkey(m["row"]) == fieldkey(s["row"])
        res["labels"][lab] += 1
        res["transitions"][(s["label"], lab)] += 1
        del old
    chunks = {(s["chunk"]["arxiv_id"], s["chunk"]["ref"]): s["chunk"] for s in sample}
    ex = Counter()
    for r in extra_rows(sample, rows, matched, n_extra) if n_extra else []:
        c = chunks[(r["arxiv_id"], r["source_ref"])]
        d = pool.get(poolkey(c["arxiv_id"], c["ref"], r))
        if d is None:
            ex["?"] += 1
            todo.append((c, r))
        else:
            ex[d["label"]] += 1
    res["extra"] = ex
    return res, todo


def fmt(res) -> dict:
    lab = res["labels"]
    n = res["kept"] - res["unlabelled"]
    ok = lab["OK"]
    lo, hi = wilson(ok, n)
    out = {"kept": res["kept"], "rejected": res["rejected"], "missing": res["missing"], "labelled": n,
           "unlabelled": res["unlabelled"], "inherited": res["inherited"], "OK": ok,
           "strict": f"{ok}/{n} = {ok / n:.3f} ({lo:.3f}-{hi:.3f})" if n else "-",
           "lenient": f"{ok}/{n - lab['U']} = {ok / (n - lab['U']):.3f}" if n - lab["U"] else "-",
           "yield": f"{ok}/{res['cells']} = {ok / res['cells']:.3f}",
           "errors": {c: lab[c] for c in CODES[1:] if lab[c]},
           "final_pass_rows": res["final_pass_rows"], "rows": res["rows"]}
    if res["extra"]:
        e = res["extra"]
        m = sum(e.values()) - e["?"]
        lo, hi = wilson(e["OK"], m)
        out["extra"] = f"{e['OK']}/{m} ({lo:.3f}-{hi:.3f}), unlabelled {e['?']}, errors " + json.dumps(
            {c: e[c] for c in CODES[1:] if e[c]})
    return out


def emit_items(todo) -> dict[str, dict]:
    items = {}
    for c, r in todo:
        k = poolkey(c["arxiv_id"], c["ref"], r)
        items[k] = {"key": k, "arxiv_id": c["arxiv_id"], "chunk_ref": c["ref"], "chunk_kind": c["kind"],
                    "title": c["title"], "abstract": c["abstract"], "chunk_text": c["text"],
                    "row": {f: r.get(f) for f in (*LABEL_FIELDS, "value", "n_samples", "uncertainty")}}
    return items


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--emit", type=Path, help="write rows that need a label (JSONL, deduplicated)")
    ap.add_argument("--extra", type=int, default=0)
    ap.add_argument("--transitions", action="store_true")
    ap.add_argument("--json", type=Path, help="write the per-run results as JSON")
    ap.add_argument("--split", choices=("dev", "test"), default="dev",
                    help="dev: the n=150 cells (default); test: the held-out cells of eval/heldout183")
    ap.add_argument("--gate-table", type=float, default=None, metavar="T")
    ap.add_argument("--gate-cell", type=float, default=None, metavar="T")
    ap.add_argument("--curve", choices=("table", "cell"), default=None)
    ap.add_argument("--thetas", type=float, nargs="+", default=list(agreement.THETAS))
    ap.add_argument("--choose", action="store_true", help="with --curve and --split dev: print the chosen threshold")
    a = ap.parse_args(argv)
    if a.choose and (not a.curve or a.split != "dev"):
        ap.error("--choose needs --curve and --split dev: the threshold is never chosen on the test cells")
    if a.gate_table is not None and a.gate_cell is not None:
        ap.error("give --gate-table or --gate-cell, not both")
    sample = load_sample() if a.split == "dev" else load_heldout()
    pool = load_pool(POOL if a.split == "dev" else POOL_TEST)
    todo_all, table, units = [], {}, []
    for d in a.runs:
        rows = load_run(d)
        if a.curve:
            units += units_for_run(sample, rows, pool, d.name if d.suffix != ".jsonl" else d.stem, a.split)
        if a.gate_table is not None:
            rows = agreement.gate(rows, "table", a.gate_table)
        if a.gate_cell is not None:
            rows = agreement.gate(rows, "cell", a.gate_cell)
        res, todo = score_run(sample, rows, pool, a.extra)
        todo_all += todo
        name = f"{d.parent.name}:{d.stem}" if d.suffix == ".jsonl" else d.name
        table[name] = fmt(res)
        if a.transitions:
            table[name]["transitions"] = {f"{o}->{n}": c for (o, n), c in sorted(res["transitions"].items())}
    for name, row in table.items():
        print(name, json.dumps(row))
    if a.curve:
        cells = [s["id"] for s in sample]
        result = {"mode": a.curve, "split": a.split, "cells": len(cells), "runs": len(a.runs),
                  "curve": agreement.curve(units, a.curve, a.thetas, cells, len(a.runs))}
        if a.choose:
            result["chosen"] = agreement.choose_threshold(units, a.curve, a.thetas, n_cells=len(cells) * len(a.runs))
        print(json.dumps(result, default=str))
        table["_curve"] = result
    if a.json:
        a.json.write_text(json.dumps(table, indent=1, default=str) + "\n")
    if a.emit:
        items = emit_items(todo_all)
        with a.emit.open("w") as f:
            for it in items.values():
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        print(f"emit: {len(items)} rows need a label -> {a.emit}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
