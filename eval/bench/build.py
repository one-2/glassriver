"""Freeze the benchmark chunk set into chunks.jsonl (GR 20). Run once.

The benchmark reads chunk text from this file, not from a work database. A change to the
paper parser cannot move or rewrite a benchmark chunk, so old labels stay valid.

  uv run python eval/bench/build.py --v5-work V5.sqlite --test-work WORK.sqlite

dev  = the 31 chunks of the extract-v5 run (eval/runs/extract_v5_heldout_qwen36.jsonl).
test = 2 random located chunks (seed 20) from each of 24 papers that no earlier sample or
       judge gold set uses. No prompt is tuned on test."""
import argparse
import json
import random
import sqlite3
from pathlib import Path

E = Path(__file__).resolve().parent.parent


def db(path):
    c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    return c


def record(c, aid, ref, split):
    ch = c.execute("SELECT * FROM chunks WHERE arxiv_id = ? AND ref = ?", (aid, ref)).fetchone()
    p = c.execute("SELECT title, abstract FROM corpus WHERE arxiv_id = ?", (aid,)).fetchone()
    return {"arxiv_id": aid, "ref": ref, "kind": ch["kind"], "split": split,
            "title": p["title"], "abstract": p["abstract"], "text": ch["text"]}


ap = argparse.ArgumentParser()
ap.add_argument("--v5-work", required=True)
ap.add_argument("--test-work", required=True)
a = ap.parse_args()
out = []
v5 = db(a.v5_work)
for ln in open(E / "runs" / "extract_v5_heldout_qwen36.jsonl"):
    r = json.loads(ln)
    out.append(record(v5, r["arxiv_id"], r["ref"], "dev"))
t = db(a.test_work)
rnd = random.Random(20)
for (aid,) in t.execute("SELECT DISTINCT arxiv_id FROM chunks ORDER BY 1").fetchall():
    refs = sorted({r[0] for r in t.execute("SELECT ref FROM chunks WHERE arxiv_id = ?", (aid,))})
    for ref in rnd.sample(refs, min(2, len(refs))):
        out.append(record(t, aid, ref, "test"))
(E / "bench" / "chunks.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
print({s: sum(x["split"] == s for x in out) for s in ("dev", "test")})
