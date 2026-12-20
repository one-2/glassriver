"""GR 178: re-score the GB 52 method runs offline with the deterministic metric layer (glassriver/metrics.py).

  python3 eval/gb52_method/metric_layer.py                       the six runs control-r1..3, rolecheck-r1..3
  python3 eval/gb52_method/metric_layer.py runs/control-r1 ...   chosen runs
  --json out.json    write the table; --detail list every row the layer drops or changes

No model call, no database. The layer runs on the rows the run passed (`final_pass`), one chunk at a time, as in
the pipeline. A row it fails is dropped. A row it splits keeps the parent's verdict (assumption: the judge would
pass each part). The labels of eval/gb52_method/labels.jsonl and eval/gb52_gate/precision_labels.jsonl belong to
a row's fields. A row the layer changes has new fields, so it needs a new label: `--emit FILE` writes every kept
cell whose row has no label (blind: chunk, title, abstract, row only). Label them with the rubric, append them to
labels.jsonl, and run again.

Precision (one definition, strict): OK cells / kept cells over the same 150 cells before and after. A cell is kept
when the run passes a row for it; U, every error and a kept row with no label count as not OK. See `paired()`.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import score  # noqa: E402
from glassriver import metrics  # noqa: E402

DEFAULT_RUNS = [f"{k}-r{i}" for k in ("control", "rolecheck") for i in (1, 2, 3)]
NEW_ID = 10**6


def hib(v):
    return None if v is None else int(bool(v))


def sig(r: dict) -> tuple:
    return (score.norm(r.get("metric")), score.number(r.get("value_text")), hib(r.get("higher_is_better")))


def gate_codes() -> dict[str, list[str]]:
    out = {}
    for line in score.GATE_LABELS.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            out[d["id"]] = d.get("codes") or ([d["label"]] if d["label"] != "OK" else [])
    return out


def run_layer(rows: list[dict], chunks: dict) -> tuple[list[dict], dict[int, dict], list[tuple[dict, str]]]:
    """(rows after the layer, parent row by new row id, failed rows). Only `final_pass` rows go in."""
    by_chunk: dict[tuple, list[dict]] = {}
    for r in rows:
        if r.get("final_pass"):
            by_chunk.setdefault((r["arxiv_id"], r["source_ref"]), []).append(r)
    parent = {r["id"]: r for r in rows}
    out: list[dict] = [{**r} for r in rows if not r.get("final_pass")]
    failed: list[tuple[dict, str]] = []
    nxt = NEW_ID
    for k, rs in by_chunk.items():
        chunk = chunks.get(k)
        if chunk is None:
            out += [{**r} for r in rs]
            continue
        kept, bad = metrics.apply([{**r} for r in rs], chunk)
        kept = [{**q, "higher_is_better": hib(q.get("higher_is_better"))} for q in kept]  # the database holds 0/1
        failed += bad
        seen: set[int] = set()
        for q in kept:
            if q["id"] in seen:
                parent[nxt] = parent[q["id"]]
                q = {**q, "id": nxt}
                nxt += 1
            seen.add(q["id"])
            out.append(q)
        for q, why in bad:
            out.append({**q, "final_pass": False, "layer_fail": why})
    return out, parent, failed


def score_one(sample, rows, pool, gcodes, chunks, todo=None, cells=None):
    """`todo` collects (chunk, row) of changed rows with no label; `cells` collects per-cell outcomes."""
    before = score.match(sample, rows)
    new_rows, parent, failed = run_layer(rows, chunks)
    after = score.match(sample, new_rows)
    res = Counter()
    detail = []

    def info(i, r):
        s = sample[i]
        lab = score.label_of(s, r, pool)
        if score.fieldkey(r) == score.fieldkey(s["row"]):
            codes = gcodes.get(s["id"], [])
        else:
            d = pool.get(score.poolkey(s["chunk"]["arxiv_id"], s["chunk"]["ref"], r))
            codes = (d or {}).get("codes") or ([lab] if lab and lab != "OK" else [])
        return lab, codes

    for i, (b, a) in enumerate(zip(before, after)):
        if b["status"] != "kept":
            res["not_kept_before"] += 1
            continue
        old_lab, old_codes = info(i, b["row"])
        res["kept_before"] += 1
        res["OK_before"] += old_lab == "OK"
        res["E4_before"] += old_lab == "E4"
        res["E4_in_codes_before"] += "E4" in old_codes
        res["labelled_before"] += old_lab is not None
        if a["status"] != "kept":
            kind = "OK" if old_lab == "OK" else "E4" if old_lab == "E4" else "err"
            res[f"dropped_{kind}"] += 1
            res["E4_dropped"] += old_lab == "E4"
            why = next((w for q, w in failed if q["id"] == b["row"]["id"]), "other row matched the cell")
            detail.append({"cell": sample[i]["id"], "old": old_lab, "codes": old_codes, "event": "dropped", "why": why,
                           "metric": b["row"]["metric"], "value_text": b["row"]["value_text"]})
            continue
        r = a["row"]
        res["kept_after"] += 1
        p = parent.get(r["id"], r)
        if sig(r) != sig(p):  # the layer changed the metric, the printed number or the direction of this cell's row
            res["changed"] += 1
            ph, rh = hib(p.get("higher_is_better")), hib(r.get("higher_is_better"))
            res["hib_flip"] += ph is not None and rh is not None and ph != rh
            res["hib_to_null"] += ph is not None and rh is None
            res["split"] += score.norm(r["metric"]) != score.norm(p["metric"])
            detail.append({"cell": sample[i]["id"], "old": old_lab, "codes": old_codes, "event": "changed",
                           "metric": [p["metric"], r["metric"]], "value_text": [p["value_text"], r["value_text"]],
                           "higher_is_better": [ph, rh]})
    if cells is not None or todo is not None:
        for i, (b, a) in enumerate(zip(before, after)):
            kb, ka = b["status"] == "kept", a["status"] == "kept"
            lb = score.label_of(sample[i], b["row"], pool) if kb else None
            la = score.label_of(sample[i], a["row"], pool) if ka else None
            if ka and la is None and todo is not None:  # also a cell the run did not keep before (a new part)
                todo.append((sample[i]["chunk"], a["row"]))
            if cells is not None:
                cells.append({"kept_before": kb, "label_before": lb, "kept_after": ka, "label_after": la,
                              "unlabelled_after": ka and la is None})
    # rows with a new part that matches no labelled cell
    res["rows_before"] = sum(1 for r in rows if r.get("final_pass"))
    res["rows_after"] = sum(1 for r in new_rows if r.get("final_pass"))
    res["failed_rows"] = len(failed)
    return res, detail


def table(res: Counter) -> dict:
    """Counts of what the layer does. Precision and E4 are in `paired()` (one definition, over all cells)."""
    return {
        "dropped_by_layer": {"OK": res["dropped_OK"], "E4": res["dropped_E4"], "other_error": res["dropped_err"]},
        "cells_with_changed_row": res["changed"],
        "hib_flips": res["hib_flip"], "hib_set_to_null": res["hib_to_null"], "metric_renamed": res["split"],
        "rows_passed_before": res["rows_before"], "rows_passed_after": res["rows_after"],
        "rows_failed_by_layer": res["failed_rows"],
    }


def paired(cells: list[dict], boot: int = 2000, seed: int = 178) -> dict:
    """Precision before and after over the same cells, and the paired change with a 95% interval.

    Definition (strict): precision = OK cells / kept cells. A cell is kept when the run passes a row for it
    (score.match); it is OK when that row's label is OK. U and every error count as not OK. A kept cell with no label
    counts as not OK and shows in `unlabelled_after`. Before and after use the same n cells; a cell kept in only one
    state counts in that state only. E4 counts the kept cells whose label is E4.

    The interval is a percentile bootstrap that resamples cells (n = len(cells)) and keeps each cell's before and
    after outcome together. It treats the cells as independent draws and the run as fixed (one run, not the
    run-to-run spread). A cell with an unlabelled kept row after the layer counts as not OK (floor)."""
    import random

    cells = [{**c, "ok_before": c["label_before"] == "OK", "ok_after": c["label_after"] == "OK"} for c in cells]

    def prec(cs, key_k, key_ok):
        k = sum(c[key_k] for c in cs)
        return (sum(c[key_ok] for c in cs) / k) if k else None

    pb, pa = prec(cells, "kept_before", "ok_before"), prec(cells, "kept_after", "ok_after")
    out = {"n_cells": len(cells), "kept_before": sum(c["kept_before"] for c in cells),
           "kept_after": sum(c["kept_after"] for c in cells), "unlabelled_after": sum(c["unlabelled_after"] for c in cells),
           "ok_before": sum(c["ok_before"] for c in cells), "ok_after": sum(c["ok_after"] for c in cells),
           "E4_before": sum(c["label_before"] == "E4" for c in cells),
           "E4_after": sum(c["label_after"] == "E4" for c in cells),
           "precision_before": pb, "precision_after": pa}
    if pb is None or pa is None:
        return {**out, "change": None, "ci95": None}
    rng, diffs = random.Random(seed), []
    for _ in range(boot):
        cs = [cells[rng.randrange(len(cells))] for _ in cells]
        x, y = prec(cs, "kept_before", "ok_before"), prec(cs, "kept_after", "ok_after")
        if x is not None and y is not None:
            diffs.append(y - x)
    diffs.sort()
    lo, hi = (diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs)) - 1]) if diffs else (None, None)
    return {**out, "change": pa - pb, "ci95": [lo, hi],
            "yield_before": out["ok_before"] / len(cells), "yield_after": out["ok_after"] / len(cells)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--detail", action="store_true")
    ap.add_argument("--emit", type=Path, help="write the changed rows that have no label (JSONL, blind: no run, no old label)")
    ap.add_argument("--named", choices=("all", "any"), default=metrics.NAMED,
                    help="metric check: all tokens or any token of the metric must be in the header path or caption")
    a = ap.parse_args(argv)
    metrics.NAMED = a.named
    runs = a.runs or [HERE / "runs" / n for n in DEFAULT_RUNS]
    sample, pool, gcodes = score.load_sample(), score.load_pool(), gate_codes()
    chunks = {(s["chunk"]["arxiv_id"], s["chunk"]["ref"]): s["chunk"] for s in sample}
    allres, alldetail, todo = {}, {}, []
    for d in runs:
        cells: list[dict] = []
        res, detail = score_one(sample, score.load_run(d), pool, gcodes, chunks, todo, cells)
        allres[d.name] = {**table(res), "paired": paired(cells)}
        alldetail[d.name] = detail
        print(d.name, json.dumps(allres[d.name]))
    if a.detail:
        for name, det in alldetail.items():
            for ev in det:
                print(name, json.dumps(ev, ensure_ascii=False))
    if a.emit:
        items = score.emit_items(todo)
        with a.emit.open("w") as f:
            for it in items.values():
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        print(f"emit: {len(items)} distinct rows need a label -> {a.emit}")
    if a.json:
        a.json.write_text(json.dumps(allres, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
