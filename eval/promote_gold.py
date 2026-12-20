"""GR 185. Labels for the promotion check: may a candidate-tier GlassBay entry become a checked entry?

  GLASSBAY_DIR=<dir with catalogs/> GLASSBAY_SHA=<sha> python3 eval/promote_gold.py sample [OUT SEED TOTAL FLOOR [EXCLUDE.json ...]]   draw a sample -> eval/promote_sample.json
  python3 eval/promote_gold.py inputs OUT_DIR           write rubric.md and the batches for the labellers
  python3 eval/promote_gold.py build LABELS_A LABELS_B [LABELS_C]  merge two labellers -> eval/promote_gold.jsonl; print agreement
  python3 eval/promote_gold.py agree                    print the agreement again from eval/promote_gold.jsonl

The decision label `promote` is the GR 139 field `correct`: every field passes and no error type is set. The rubric and the labeller
output format are those of eval/candidate_gold.py (GR 139). This sample is new: it leaves out every id of the GR 139 sample, so the
GR 139 labels (eval/candidate_gold.jsonl) serve as the tuning set and these labels as the held-out set.
Two labellers label every entry alone. Where they differ on `promote`, a third reading (the adjudicator) decides; the label records both.
"""
import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import candidate_gold as G  # noqa: E402

ROOT = G.ROOT
SAMPLE = Path(os.environ.get("PROMOTE_SAMPLE") or ROOT / "eval/promote_sample.json")  # PROMOTE_SAMPLE and PROMOTE_GOLD pick a later set (round 2)
GOLD = Path(os.environ.get("PROMOTE_GOLD") or ROOT / "eval/promote_gold.jsonl")
SEED = 18501
TOTAL = 90
FLOOR = 6
BATCH = 15


def sample(out=None, seed=SEED, total=TOTAL, floor=FLOOR, exclude=()):
    """Draw a sample. `exclude`: sample files whose ids are left out, besides the GR 139 sample (always)."""
    gb = os.environ["GLASSBAY_DIR"]
    out = Path(out) if out else SAMPLE
    old = set(json.loads(G.SAMPLE.read_text())["items"])
    for path in exclude:
        old |= set(json.loads(Path(path).read_text())["items"])
    pool = {}
    for path in sorted(Path(gb, "catalogs/_candidates").glob("*/*.json")):
        try:
            e = json.loads(path.read_text())
        except ValueError:
            continue
        key = f"{path.parent.name}/{path.stem}"
        if isinstance(e, dict) and e.get("tier") in ("candidate", "uncertain") and key not in old:
            pool[key] = e
    by_cat = {}
    for key in sorted(pool):
        by_cat.setdefault(key.split("/")[0], []).append(key)
    pools = {c: len(v) for c, v in by_cat.items()}
    alloc = G.allocate(pools, total, floor)
    rng = random.Random(seed)
    items, tiers = {}, {}
    for c in sorted(by_cat):
        for key in rng.sample(by_cat[c], alloc[c]):
            items[key] = G.shown(pool[key])
            tiers[key] = pool[key]["tier"]
    out.write_text(json.dumps({
        "note": f"GR 185 sample. random.Random({seed}).sample over the sorted keys of each catalogue, tiers candidate and uncertain, "
                f"ids of the GR 139 sample{' and of ' + ', '.join(Path(x).name for x in exclude) if exclude else ''} left out; "
                f"floor {floor} per catalogue, rest in proportion to pool size, total {total}.",
        "glassbay": os.environ.get("GLASSBAY_SHA", "unknown"), "seed": seed, "pool": pools, "drawn": alloc, "tier": tiers, "items": items},
        indent=1, ensure_ascii=False) + "\n")
    print(pools, alloc, Counter(tiers.values()))


def inputs(out):
    G.SAMPLE_BACKUP = G.SAMPLE
    G.SAMPLE = SAMPLE
    try:
        G.inputs(out)
    finally:
        G.SAMPLE = G.SAMPLE_BACKUP


def read(dirpath):
    rows, bad = {}, []
    data = json.loads(SAMPLE.read_text())
    ids = set(data["items"])
    for path in sorted(Path(dirpath).glob("batch-*.labels.jsonl")):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                bad.append(line[:40])
                continue
            if G.valid(r, ids):
                rows[r["id"]] = r
            else:
                bad.append(r.get("id") if isinstance(r, dict) else line[:40])
    return rows, bad


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(v) / n) * (b.count(v) / n) for v in set(a) | set(b))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def agree(rows):
    """Agreement of the two labellers. rows: the gold rows with `a` and `b` (each a labeller's raw answer)."""
    n = len(rows)
    print(f"entries with two labels: n={n}")
    pa = [G.correct(r["a"]) for r in rows]
    pb = [G.correct(r["b"]) for r in rows]
    k = sum(x == y for x, y in zip(pa, pb))
    print(f"  promote decision: agree {G.fmt(k, n)}; Cohen kappa {kappa(pa, pb):.3f}; A promotes {sum(pa)}, B promotes {sum(pb)}")
    cw = [(r["a"]["clearly_wrong"], r["b"]["clearly_wrong"]) for r in rows]
    print(f"  clearly_wrong: agree {G.fmt(sum(x == y for x, y in cw), n)}; both {sum(x and y for x, y in cw)}, one {sum(x != y for x, y in cw)}")
    for f in G.FIELDS:
        vals = [(r["a"][f], r["b"][f]) for r in rows]
        print(f"  {f}: agree {G.fmt(sum(x == y for x, y in vals), n)}")


def build(dir_a, dir_b, dir_c=None):
    a, bad_a = read(dir_a)
    b, bad_b = read(dir_b)
    c, _ = read(dir_c) if dir_c else ({}, [])
    both = sorted(set(a) & set(b))
    rows = []
    for key in both:
        row = {"id": key, "catalog": key.split("/")[0], "a": a[key], "b": b[key]}
        pa, pb = G.correct(a[key]), G.correct(b[key])
        row["agree"] = pa == pb
        if row["agree"]:
            row["final"], row["clearly_wrong"] = pa, bool(a[key]["clearly_wrong"] and b[key]["clearly_wrong"])
        elif key in c:  # The two differ: the third, blind reading decides (majority of three).
            row["c"] = c[key]
            row["final"] = G.correct(c[key])
            votes = [a[key]["clearly_wrong"], b[key]["clearly_wrong"], c[key]["clearly_wrong"]]
            row["clearly_wrong"] = sum(votes) >= 2
        else:
            row["final"], row["clearly_wrong"] = None, None  # Unresolved. Left out of scoring.
        rows.append(row)
    GOLD.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"labeller A {len(a)} (rejected {bad_a}); labeller B {len(b)} (rejected {bad_b}); both {len(both)}")
    agree(rows)


def main():
    cmd = sys.argv[1]
    if cmd == "sample":  # sample [OUT SEED TOTAL FLOOR [EXCLUDE.json ...]]
        a = sys.argv[2:]
        sample(*(a[0:1] + [int(x) for x in a[1:4]] + [a[4:]]) if a else ())
    elif cmd == "inputs":
        inputs(sys.argv[2])
    elif cmd == "build":
        build(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    elif cmd == "agree":
        agree([json.loads(line) for line in GOLD.read_text().splitlines() if line.strip()])


if __name__ == "__main__":
    main()
