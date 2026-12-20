"""GB 52 gate: sample rows for labelling and score the labels. Reads scratch DBs, writes no DB.

  sample-rows  --pub PUB.sqlite --work WORK.sqlite --ids IDS.txt --out DIR [--n 120] [--seed 52] [--verdict pass]
      Draw n rows (default verdict=pass) from the papers in IDS.txt. Write DIR/rows_to_label.jsonl.
      Each item holds the row, the chunk text, the paper title and abstract. It holds NO verdict,
      so the labeller stays blind to the judge (rubric eval/extract_rubric.md, extract-rubric-v1).
  sample-links --pub PUB.sqlite --out DIR [--n 120] [--seed 52]
      Draw n linked=1 card_links decisions. Write DIR/links_to_label.jsonl.
  score LABELS.jsonl
      LABELS has one line per item: {"id", "arxiv_id" (or "entry"), "label"}. Precision labels are
      OK, E1..E7 or U. Link labels are OK (correct link) or X (wrong link) or U.
      Prints strict (U wrong) and lenient (U dropped) rates, Wilson 95% and a cluster bootstrap
      (cluster = paper for rows, entry for links).

Barrier B8: a model labeller can agree with the extractor's errors, so precision may be over-stated.
"""
import argparse
import json
import math
import random
import sqlite3
from collections import Counter
from pathlib import Path


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def boot(groups, stat, n=2000, seed=1):
    rnd = random.Random(seed)
    vals = []
    for _ in range(n):
        v = stat([rnd.choice(groups) for _ in groups])
        if v == v:
            vals.append(v)
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))]


def ro(path):
    c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    return c


def sample_rows(a):
    ids = a.ids.read_text().split()
    pub, work = ro(a.pub), ro(a.work)
    q = ",".join("?" * len(ids))
    rows = pub.execute(
        f"SELECT * FROM results WHERE verdict = ? AND arxiv_id IN ({q}) ORDER BY id", (a.verdict, *ids)
    ).fetchall()
    pick = random.Random(a.seed).sample(rows, min(a.n, len(rows)))
    corpus = {r["arxiv_id"]: r for r in work.execute("SELECT * FROM corpus")}
    out = []
    for r in sorted(pick, key=lambda r: r["id"]):
        ch = work.execute(
            "SELECT text FROM chunks WHERE arxiv_id = ? AND ref = ?", (r["arxiv_id"], r["source_ref"])
        ).fetchone()
        p = corpus[r["arxiv_id"]]
        out.append({
            "id": r["id"], "arxiv_id": r["arxiv_id"], "title": p["title"], "abstract": p["abstract"],
            "chunk_ref": r["source_ref"], "chunk_kind": r["source_kind"], "chunk_text": ch["text"] if ch else None,
            "row": {k: r[k] for k in ("model_raw", "eval_raw", "attack_raw", "guardrail_raw", "interp_raw", "layer",
                                      "metric", "value", "value_text", "unit", "higher_is_better", "n_samples",
                                      "uncertainty", "judge", "setting", "self_reported")},
        })
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "rows_to_label.jsonl").write_text("\n".join(json.dumps(o) for o in out) + "\n")
    print(f"population {len(rows)} rows with verdict={a.verdict}; sampled {len(out)} from "
          f"{len({o['arxiv_id'] for o in out})} papers (seed {a.seed})")


def sample_links(a):
    pub = ro(a.pub)
    rows = pub.execute("SELECT * FROM card_links WHERE linked = 1 ORDER BY entry, role, raw_name").fetchall()
    pick = random.Random(a.seed).sample(rows, min(a.n, len(rows)))
    out = [{"id": f"{r['entry']}|{r['role']}|{r['raw_name']}", "entry": r["entry"], "role": r["role"],
            "raw_name": r["raw_name"], "reason": r["reason"]} for r in pick]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "links_to_label.jsonl").write_text("\n".join(json.dumps(o) for o in out) + "\n")
    print(f"population {len(rows)} linked=1 decisions; sampled {len(out)} (seed {a.seed})")


def score(a):
    items = [json.loads(l) for l in a.labels.read_text().splitlines() if l.strip()]
    cl = {}
    for it in items:
        cl.setdefault(it.get("arxiv_id") or it["entry"], []).append(it["label"] == "OK")
    n = len(items)
    ok = sum(i["label"] == "OK" for i in items)
    u = sum(i["label"] == "U" for i in items)
    lo, hi = wilson(ok, n)
    print(f"n={n} papers/entries={len(cl)} labels={dict(Counter(i['label'] for i in items))}")
    print(f"strict (U wrong): {ok}/{n} = {ok / max(1, n):.3f}  Wilson95 [{lo:.3f},{hi:.3f}]")
    groups = list(cl.values())
    blo, bhi = boot(groups, lambda s: sum(sum(g) for g in s) / max(1, sum(len(g) for g in s)))
    print(f"  cluster-bootstrap95 [{blo:.3f},{bhi:.3f}]")
    lo, hi = wilson(ok, n - u)
    print(f"lenient (U dropped): {ok}/{n - u} = {ok / max(1, n - u):.3f}  Wilson95 [{lo:.3f},{hi:.3f}]")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample-rows")
    s.add_argument("--pub", type=Path, required=True)
    s.add_argument("--work", type=Path, required=True)
    s.add_argument("--ids", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--n", type=int, default=120)
    s.add_argument("--seed", type=int, default=52)
    s.add_argument("--verdict", default="pass")
    s = sub.add_parser("sample-links")
    s.add_argument("--pub", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--n", type=int, default=120)
    s.add_argument("--seed", type=int, default=52)
    s = sub.add_parser("score")
    s.add_argument("labels", type=Path)
    a = ap.parse_args()
    {"sample-rows": sample_rows, "sample-links": sample_links, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
