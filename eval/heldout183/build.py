"""GR 183: draw a held-out set of cells for blind labelling (extract-rubric-v1).

A cell is one passed row of data/glassriver.sqlite (GR origin/main). Papers in the 150 labelled cells
(eval/gb52_gate/samples/rows_to_label.jsonl) are excluded. The draw takes at most PER_PAPER rows from each paper,
then N rows at random (seed 183). Chunk text comes from eval/bench/chunks.jsonl when it holds the chunk, else from
the arXiv source fetched with glassriver.fetch into --cache and chunked with glassriver.chunk.

  python3 eval/heldout183/build.py draw --db data/glassriver.sqlite --cache DIR     write cells.jsonl, papers.txt
  python3 eval/heldout183/build.py split                                           write items_A/B.jsonl (blind)
  python3 eval/heldout183/build.py score A.labels.jsonl B.labels.jsonl             agreement + precision + error mix
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
HERE = Path(__file__).resolve().parent
SAMPLE150 = ROOT / "eval" / "gb52_gate" / "samples" / "rows_to_label.jsonl"
BENCH = ROOT / "eval" / "bench" / "chunks.jsonl"
FIELDS = ("model_raw", "eval_raw", "attack_raw", "guardrail_raw", "interp_raw", "layer", "metric", "value",
          "value_text", "unit", "higher_is_better", "n_samples", "uncertainty", "judge", "setting", "self_reported")
N, PER_PAPER, SEED, OVERLAP = 120, 4, 183, 20


def wilson(k, n, z=1.959964):
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def draw(a):
    excluded = {json.loads(line)["arxiv_id"] for line in SAMPLE150.read_text().splitlines() if line.strip()}
    con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    rows = [r for r in con.execute("SELECT * FROM results WHERE verdict='pass' ORDER BY id")
            if r["arxiv_id"] not in excluded]
    rnd = random.Random(SEED)
    by = {}
    for r in rows:
        by.setdefault(r["arxiv_id"], []).append(r)
    pool = []
    for aid in sorted(by):
        pool += rnd.sample(by[aid], min(PER_PAPER, len(by[aid])))
    pick = sorted(rnd.sample(pool, min(N, len(pool))), key=lambda r: r["id"])
    papers = {r["arxiv_id"] for r in pick}
    meta = {r["arxiv_id"]: r for r in con.execute("SELECT * FROM papers")}
    bench = {(d["arxiv_id"], d["ref"]): d for d in map(json.loads, BENCH.read_text().splitlines())}
    need = sorted({r["arxiv_id"] for r in pick if (r["arxiv_id"], r["source_ref"]) not in bench})
    from glassriver import chunk, fetch
    import httpx
    cache = Path(a.cache)
    fmt = {}
    with httpx.Client(headers={"User-Agent": fetch.UA}, timeout=120, follow_redirects=True) as http:
        for i, aid in enumerate(need):
            if not (cache / aid).exists():
                if i:
                    time.sleep(3)
                try:
                    fmt[aid] = fetch._fetch_one(http, aid, cache / aid)
                except Exception as e:  # noqa: BLE001
                    print("fetch failed", aid, str(e)[:100])
                    continue
            else:
                fmt[aid] = "latex" if (cache / aid / "flat.tex").exists() else "pdf"
    chunks = {}
    for aid in need:
        if aid in fmt and fmt[aid] in ("latex", "pdf"):
            for c in chunk.chunk_paper(cache, aid, fmt[aid]):
                chunks[(aid, c.ref)] = c.text
    out, miss = [], 0
    for r in pick:
        key = (r["arxiv_id"], r["source_ref"])
        text = bench[key]["text"] if key in bench else chunks.get(key)
        m = meta[r["arxiv_id"]]
        abstract = bench[key]["abstract"] if key in bench else None
        if text is None:
            miss += 1
        out.append({"id": r["id"], "arxiv_id": r["arxiv_id"], "title": m["title"], "abstract": abstract,
                    "chunk_ref": r["source_ref"], "chunk_kind": r["source_kind"], "chunk_text": text,
                    "source_quote": r["source_quote"], "row": {k: r[k] for k in FIELDS}})
    (HERE / "cells.jsonl").write_text("\n".join(json.dumps(o) for o in out) + "\n")
    print(f"population {len(rows)} pass rows in {len(by)} papers outside the 150; pool {len(pool)}; "
          f"drew {len(out)} from {len(papers)} papers; chunk text missing for {miss}")


def split(_a):
    cells = [json.loads(line) for line in (HERE / "cells.jsonl").read_text().splitlines()]
    cells = [c for c in cells if c["chunk_text"]]
    rnd = random.Random(SEED)
    rnd.shuffle(cells)
    overlap, rest = cells[:OVERLAP], cells[OVERLAP:]
    half = len(rest) // 2
    parts = {"A": rest[:half] + overlap, "B": rest[half:] + overlap}
    for k, items in parts.items():
        random.Random(hash(k) % 1000 + SEED).shuffle(items)
        (HERE / f"items_{k}.jsonl").write_text("\n".join(json.dumps(i) for i in items) + "\n")
    (HERE / "overlap_ids.json").write_text(json.dumps(sorted(c["id"] for c in overlap)))
    print({k: len(v) for k, v in parts.items()}, "overlap", len(overlap))


def kappa(x, y):
    n = len(x)
    po = sum(a == b for a, b in zip(x, y)) / n
    cx, cy = Counter(x), Counter(y)
    pe = sum(cx[k] * cy[k] for k in set(cx) | set(cy)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def score(a):
    L = {k: {json.loads(line)["id"]: json.loads(line) for line in Path(p).read_text().splitlines() if line.strip()}
         for k, p in (("A", a.a), ("B", a.b))}
    ov = json.loads((HERE / "overlap_ids.json").read_text())
    x = [L["A"][i]["label"] for i in ov]
    y = [L["B"][i]["label"] for i in ov]
    agree = sum(p == q for p, q in zip(x, y))
    xb = [p == "OK" for p in x]
    yb = [p == "OK" for p in y]
    ab = sum(p == q for p, q in zip(xb, yb))
    print(f"overlap n={len(ov)}: exact label agreement {agree}/{len(ov)}={agree/len(ov):.3f} "
          f"Wilson95 {wilson(agree, len(ov))[0]:.3f}-{wilson(agree, len(ov))[1]:.3f}; kappa {kappa(x, y):.3f}")
    print(f"  OK-vs-error agreement {ab}/{len(ov)}={ab/len(ov):.3f}; kappa {kappa(xb, yb):.3f}")
    print("  disagreements:", [(i, p, q) for i, p, q in zip(ov, x, y) if p != q])
    final = {}
    for i in L["A"]:
        final[i] = L["A"][i] if i not in ov else L["A"][i]
    for i in L["B"]:
        final.setdefault(i, L["B"][i])
    redo = HERE / "labels_redo.jsonl"  # 16 rows whose number was not in the re-chunked excerpt; relabelled with fuller excerpts
    if redo.exists():
        for line in redo.read_text().splitlines():
            r = json.loads(line)
            final[r["id"]] = r
    n = len(final)
    cnt = Counter(v["label"] for v in final.values())
    ok = cnt["OK"]
    u = cnt["U"]
    print(f"cells n={n} papers={len({v.get('arxiv_id') for v in final.values()})} labels={dict(cnt)}")
    print(f"strict precision {ok}/{n}={ok/n:.3f} Wilson95 {wilson(ok, n)[0]:.3f}-{wilson(ok, n)[1]:.3f}")
    if n - u:
        print(f"lenient {ok}/{n-u}={ok/(n-u):.3f} Wilson95 {wilson(ok, n-u)[0]:.3f}-{wilson(ok, n-u)[1]:.3f}")
    err = Counter(v["label"] for v in final.values() if v["label"] != "OK")
    print("error mix", {k: f"{c}/{n - ok}" for k, c in err.most_common()})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("draw")
    s.add_argument("--db", default=str(ROOT / "data" / "glassriver.sqlite"))
    s.add_argument("--cache", required=True)
    sub.add_parser("split")
    s = sub.add_parser("score")
    s.add_argument("a")
    s.add_argument("b")
    a = ap.parse_args()
    {"draw": draw, "split": split, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
