"""GR 138. Ground-truth labels for the verify judge on extracted result rows.

  python3 eval/judge_gold_v2.py sample DB          draw the seeded stratified sample -> eval/judge_gold_v2_sample.json (DB = a scratch COPY of data/glassriver.sqlite)
  python3 eval/judge_gold_v2.py inputs DB OUT_DIR  write the rubric and the label batches (no verdict, no judge reason inside)
  python3 eval/judge_gold_v2.py build LABELS_DIR   merge the labeller batches + judge verdicts -> eval/judge_gold_v2.jsonl
  python3 eval/judge_gold_v2.py score              precision, recall, agreement (Wilson 95% per stratum, seeded bootstrap 95% weighted), error types

The database is opened read-only. Population: rows with verdict pass or fail from the LLM judge (judge_model not 'checks').
Positive class = "row is correct against the paper". Judge pass predicts correct; judge fail predicts wrong.
"""
import json
import math
import random
import sqlite3
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "eval/judge_gold_v2_sample.json"
GOLD = ROOT / "eval/judge_gold_v2.jsonl"
OLD_GOLD = ROOT / "eval/judge_gold.jsonl"
SEED = 13801
STRATA = {"pass": 55, "fail": 55}
BATCH = 28
ROW_FIELDS = ("model_raw", "eval_raw", "attack_raw", "guardrail_raw", "metric", "value", "value_text", "unit", "n_samples", "uncertainty",
              "judge", "setting", "source_kind", "source_ref", "source_quote")
QUERY = ("SELECT r.id, r.arxiv_id, p.url, p.title, r.verdict, " + ", ".join("r." + f for f in ROW_FIELDS) +
         " FROM results r JOIN papers p ON p.arxiv_id = r.arxiv_id WHERE r.verdict = ? AND r.judge_model IS NOT NULL AND r.judge_model != 'checks' ORDER BY r.id")
ERROR_TYPES = ("wrong_value", "wrong_model", "wrong_eval", "wrong_metric", "wrong_setting", "not_in_paper", "cited_not_original", "other")


def connect(db):
    return sqlite3.connect(f"file:{db}?mode=ro", uri=True)


def old_ids():
    """Row ids already in eval/judge_gold.jsonl (the GR 20 set). The new sample skips them."""
    if not OLD_GOLD.exists():
        return set()
    return {json.loads(l)["row"]["id"] for l in OLD_GOLD.read_text().splitlines() if l.strip()}


def sample(db, out=SAMPLE):
    con, skip, rng = connect(db), old_ids(), random.Random(SEED)
    pools, chosen = {}, {}
    for s, n in STRATA.items():
        pool = [r[0] for r in con.execute(QUERY, (s,)) if r[0] not in skip]
        pools[s] = len(pool)
        if len(pool) < n:
            raise SystemExit(f"stratum {s}: pool {len(pool)} < {n}")
        chosen[s] = sorted(rng.sample(pool, n))
    Path(out).write_text(json.dumps({"note": f"GR 138 sample. random.Random({SEED}).sample over the id-sorted pool per stratum, from a copy of data/glassriver.sqlite (origin/main). "
                                     "Pool: verdict in (pass, fail) and judge_model != 'checks'; ids in eval/judge_gold.jsonl excluded.",
                                     "seed": SEED, "query": QUERY, "pool": pools, "n": {s: len(v) for s, v in chosen.items()}, "ids": chosen}, indent=1) + "\n")
    print(pools, {s: len(v) for s, v in chosen.items()})


def items(db):
    ids = json.loads(SAMPLE.read_text())["ids"]
    con = connect(db)
    out = []
    for s in STRATA:
        for r in con.execute(QUERY, (s,)):
            if r[0] in set(ids[s]):
                out.append((s, r))
    return out


def inputs(db, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = items(db)
    random.Random(SEED).shuffle(rows)
    for i in range(0, len(rows), BATCH):
        lines = []
        for _, r in rows[i:i + BATCH]:
            d = {"id": r[0], "paper": {"arxiv_id": r[1], "url": r[2], "title": r[3]}}  # r[4] is the verdict: never written
            d["row"] = {f: v for f, v in zip(ROW_FIELDS, r[5:]) if v not in (None, "")}
            lines.append(json.dumps(d, ensure_ascii=False))
        (out / f"batch-{i // BATCH + 1:02d}.jsonl").write_text("\n".join(lines) + "\n")
    print(len(rows), "rows in", -(-len(rows) // BATCH), "batches")


def build(labels_dir, out=GOLD):
    ids = json.loads(SAMPLE.read_text())["ids"]
    stratum = {i: s for s, v in ids.items() for i in v}
    rows, bad = {}, []
    for path in sorted(Path(labels_dir).glob("batch-*.labels.jsonl")):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:  # A cut-off or malformed line is rejected, not fatal.
                bad.append(line[:40])
                continue
            if not isinstance(r, dict) or r.get("id") not in stratum or r.get("label") not in ("correct", "wrong") \
                    or not r.get("reason") or not str(r.get("source", "")).startswith("http") or not r.get("location"):
                bad.append(r.get("id") if isinstance(r, dict) else line[:40])
                continue
            et = r.get("error_type") if r["label"] == "wrong" else None
            rows[r["id"]] = {"id": r["id"], "label": r["label"], "error_type": et if et in ERROR_TYPES else ("other" if et else None),
                             "reason": r["reason"], "location": r["location"], "source": r["source"],
                             "stratum": stratum[r["id"]], "judge": stratum[r["id"]]}
    Path(out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows.values()))
    print(len(rows), "labels written; rejected:", bad)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def weighted(rows, pool):
    """Weighted precision, recall, agreement. rows: label dicts; pool: {stratum: population size}.
    Per stratum the correct-rate is estimated from the sample; population counts = pool * rate."""
    n = {s: sum(r["stratum"] == s for r in rows) for s in pool}
    if not all(n.values()):
        return None
    pc = {s: sum(r["stratum"] == s and r["label"] == "correct" for r in rows) / n[s] for s in pool}
    tp, fn = pool["pass"] * pc["pass"], pool["fail"] * pc["fail"]
    fp, tn = pool["pass"] * (1 - pc["pass"]), pool["fail"] * (1 - pc["fail"])
    tot = tp + fn + fp + tn
    return {"precision": tp / (tp + fp) if tp + fp else float("nan"), "recall": tp / (tp + fn) if tp + fn else float("nan"), "agreement": (tp + tn) / tot}


def bootstrap(rows, pool, reps=2000):
    rng = random.Random(SEED)
    by = {s: [r for r in rows if r["stratum"] == s] for s in pool}
    acc = {"precision": [], "recall": [], "agreement": []}
    for _ in range(reps):
        res = [r for s in pool for r in rng.choices(by[s], k=len(by[s]))]
        w = weighted(res, pool)
        for k in acc:
            if w[k] == w[k]:
                acc[k].append(w[k])
    return {k: (sorted(v)[int(0.025 * len(v))], sorted(v)[min(int(0.975 * len(v)), len(v) - 1)]) if v else (float("nan"),) * 2 for k, v in acc.items()}


def score(path=GOLD, sample_path=SAMPLE):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    if not rows:
        print("labels n=0; nothing to score")
        return
    pool = json.loads(Path(sample_path).read_text())["pool"]
    print(f"labels n={len(rows)}; population pass={pool['pass']} fail={pool['fail']}")
    for s in ("pass", "fail"):
        sub = [r for r in rows if r["stratum"] == s]
        c = sum(r["label"] == "correct" for r in sub)
        a, name = (c, "precision (judge pass, label correct)") if s == "pass" else (len(sub) - c, "NPV (judge fail, label wrong)")
        lo, hi = wilson(a, len(sub))
        print(f"  {s}: n={len(sub)} weight={pool[s] / sum(pool.values()):.3f} {name} {a}/{len(sub)} = {a / max(len(sub), 1):.3f}, Wilson 95% {lo:.3f} to {hi:.3f}")
    w = weighted(rows, pool)
    if w:
        ci = bootstrap(rows, pool)
        for k in ("precision", "recall", "agreement"):
            print(f"  weighted {k} = {w[k]:.3f}, bootstrap 95% {ci[k][0]:.3f} to {ci[k][1]:.3f} (2000 resamples within strata, seed {SEED})")
    print("error types (label wrong):")
    wrong = Counter((r["stratum"], r.get("error_type") or "other") for r in rows if r["label"] == "wrong")
    for et in ERROR_TYPES:
        if wrong[("pass", et)] or wrong[("fail", et)]:
            print(f"  {et}: judge pass {wrong[('pass', et)]}, judge fail {wrong[('fail', et)]}")
    print("disagreements (judge pass + wrong, judge fail + correct):")
    for r in rows:
        if (r["stratum"] == "pass") == (r["label"] == "wrong"):
            print(f"  row {r['id']} judge={r['judge']} label={r['label']}: {r['reason']} ({r['source']})")


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"sample": lambda: sample(sys.argv[2]), "inputs": lambda: inputs(sys.argv[2], sys.argv[3]), "build": lambda: build(sys.argv[2]), "score": score}[cmd]()
