"""GR 20 settling test: paired base vs candidate prompt over several runs of the same chunks.

  uv run python gr20_settle.py [--dir bench/runs/settle] [--labels bench/labels_opus_v2.jsonl] [--unlabelled OUT.jsonl --cap 300]

Per run and arm: pass rows (verdict "pass") scored with the label file (key = rowkey). Per chunk and arm: OK share of the
labelled pass rows pooled over all runs of the arm. Paired difference (candidate - base) = mean over chunks that have labelled rows
in both arms. Interval: bootstrap over chunks (2000 draws, seed 1, 95%). Unlabelled pass rows are counted and can be written out."""
import argparse
import glob
import json
import random
import re
import statistics
from collections import defaultdict

from bench_score import load_labels, rowkey

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="bench/runs/settle")
ap.add_argument("--labels", default="bench/labels_opus_v2.jsonl")
ap.add_argument("--unlabelled")
ap.add_argument("--cap", type=int, default=300)
a = ap.parse_args()
labels = load_labels(a.labels)

runs = defaultdict(dict)  # arm -> run number -> list of (chunk, rowkey, row)
for p in sorted(glob.glob(f"{a.dir}/*_judged.jsonl")):
    arm, i = re.search(r"(base|fix)_(\d+)_judged", p).groups()
    rows = []
    for rec in map(json.loads, open(p)):
        if rec["rows"] is None:
            continue
        rows += [((rec["arxiv_id"], rec["ref"]), rowkey(x), x) for x in rec["rows"] if x.get("verdict") == "pass"]
    runs[arm][int(i)] = rows
# only run numbers present in both arms are paired
common = sorted(set(runs["base"]) & set(runs["fix"]))
print("runs per arm (paired):", common, "| all:", {k: sorted(v) for k, v in runs.items()})
ok, tot, unl = {"base": defaultdict(int), "fix": defaultdict(int)}, {"base": defaultdict(int), "fix": defaultdict(int)}, {}
for arm in runs:
    run_prec = []
    for i in common:
        o = n = 0
        for c, k, x in runs[arm][i]:
            l = labels.get((*c, k))
            if l:
                n += 1; o += l["label"] == "OK"; tot[arm][c] += 1; ok[arm][c] += l["label"] == "OK"
            else:
                unl[(*c, k)] = x
        run_prec.append(o / n if n else float("nan"))
    print(f"{arm}: run-level labelled OK share per run {[round(p, 3) for p in run_prec]}; mean {statistics.mean(run_prec):.3f}, "
          f"SD {statistics.pstdev(run_prec):.3f} (n runs {len(run_prec)})")
chunks = sorted(set(tot["base"]) & set(tot["fix"]))
share = {arm: {c: ok[arm][c] / tot[arm][c] for c in chunks} for arm in ok}
d = {c: share["fix"][c] - share["base"][c] for c in chunks}
rnd = random.Random(1)
boots = sorted(statistics.mean(d[c] for c in rnd.choices(chunks, k=len(chunks))) for _ in range(2000))
print(f"chunks in both arms with labelled rows: {len(chunks)}")
for arm in ("base", "fix"):
    print(f"{arm}: chunk-mean OK share {statistics.mean(share[arm].values()):.3f}; pooled {sum(ok[arm][c] for c in chunks)}/{sum(tot[arm][c] for c in chunks)}")
print(f"paired difference (fix - base), chunk-mean: {statistics.mean(d.values()):+.3f} bootstrap95 [{boots[50]:+.3f},{boots[1949]:+.3f}]; "
      f"chunks fix>base {sum(v > 0 for v in d.values())}, equal {sum(v == 0 for v in d.values())}, fix<base {sum(v < 0 for v in d.values())}")
print(f"unlabelled distinct pass rows: {len(unl)}")
if a.unlabelled:
    by = defaultdict(list)  # round-robin over chunks, so a large table does not use the whole cap
    for k in sorted(unl):
        by[k[:2]].append(k)
    for v in by.values():
        random.Random(1).shuffle(v)
    keys = [by[c][j] for j in range(max(map(len, by.values()), default=0)) for c in sorted(by) if j < len(by[c])]
    with open(a.unlabelled, "w") as f:
        for k in keys[: a.cap]:
            f.write(json.dumps({"arxiv_id": k[0], "ref": k[1], "row": {x: unl[k].get(x) for x in ("model", "eval", "attack", "guardrail", "metric", "value_text", "unit", "higher_is_better", "setting")}}) + "\n")
