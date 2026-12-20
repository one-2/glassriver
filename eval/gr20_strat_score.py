"""GR 20: stratified precision of the pass rows, from a per-chunk labelled sample.

  uv run python gr20_strat_score.py JUDGED.jsonl [--labels bench/labels_opus_v2.jsonl]

Rows of one chunk are alike, and one large table can hold hundreds of pass rows. So the estimate is
stratified by chunk: precision = sum over chunks (pass rows in chunk x labelled OK share of the chunk) / all pass rows,
over the chunks that have at least one labelled row. Interval: bootstrap that resamples labelled rows inside each
chunk, 2000 draws, 95%. Also printed: the unweighted share of labelled rows, and the count per error code."""
import argparse
import json
import random
from collections import Counter, defaultdict

from bench_score import load_labels, rowkey

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--labels", default="bench/labels_opus_v2.jsonl")
a = ap.parse_args()
labels = load_labels(a.labels)
npass, lab = Counter(), defaultdict(list)
for rec in map(json.loads, open(a.run)):
    k = (rec["arxiv_id"], rec["ref"])
    for x in rec["rows"] or []:
        if x.get("verdict") != "pass":
            continue
        npass[k] += 1
        l = labels.get((*k, rowkey(x)))
        if l:
            lab[k].append(l["label"])
chunks = [k for k in lab]


def est(sample):
    num = den = 0
    for k, ls in sample.items():
        num += npass[k] * sum(l == "OK" for l in ls) / len(ls)
        den += npass[k]
    return num / den


rnd = random.Random(1)
draws = sorted(est({k: [rnd.choice(lab[k]) for _ in lab[k]] for k in chunks}) for _ in range(2000))
n = sum(len(v) for v in lab.values())
flat = [l for v in lab.values() for l in v]
print(f"{a.run}: pass rows {sum(npass.values())} in {len(npass)} chunks; labelled {n} in {len(chunks)} chunks "
      f"(pass rows in unlabelled chunks: {sum(v for k, v in npass.items() if k not in lab)})")
print(f"stratified strict precision {est(lab):.3f}  bootstrap95 [{draws[50]:.3f},{draws[1949]:.3f}]; "
      f"unweighted {sum(l == 'OK' for l in flat)}/{n} = {sum(l == 'OK' for l in flat)/n:.3f}; labels {dict(Counter(flat))}")
