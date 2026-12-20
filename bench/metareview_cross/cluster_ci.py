"""Paper-clustered 95% intervals for the labels_v2.csv shares. Cluster bootstrap over papers: resample the papers
with replacement, recompute each share as (flags with the label) / (flags drawn). Percentile interval.
Usage: python3 cluster_ci.py [--seed 54] [--draws 10000]"""
import argparse
import csv
import random
from collections import Counter
from pathlib import Path


def cluster_ci(rows, seed=54, draws=10000):
    """rows: (paper, label). Returns {label: (share, lo, hi)}, flags per paper. Empty input gives {}."""
    if not rows:
        return {}, {}
    papers = sorted({p for p, _ in rows})
    by = {p: Counter(lab for q, lab in rows if q == p) for p in papers}
    labels = sorted({lab for _, lab in rows})
    rng = random.Random(seed)
    sims = {lab: [] for lab in labels}
    for _ in range(draws):
        tot, c = 0, Counter()
        for p in (rng.choice(papers) for _ in papers):
            c.update(by[p])
            tot += sum(by[p].values())
        for lab in labels:
            sims[lab].append(c[lab] / tot)
    out = {}
    for lab in labels:
        s = sorted(sims[lab])
        out[lab] = (sum(1 for _, x in rows if x == lab) / len(rows), s[int(0.025 * draws)], s[int(0.975 * draws) - 1])
    return out, {p: sum(by[p].values()) for p in papers}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=54)
    ap.add_argument("--draws", type=int, default=10000)
    a = ap.parse_args()
    rd = list(csv.DictReader(open(Path(__file__).with_name("labels_v2.csv"))))
    rows = [(r["arxiv_id"], r["label"].split(" (")[0]) for r in rd]
    out, per = cluster_ci(rows, a.seed, a.draws)
    print(len(rows), "flags", len(per), "papers", per)
    for lab, (s, lo, hi) in out.items():
        print(f"{lab}: {s:.2f} cluster95 {lo:.2f} to {hi:.2f}")


if __name__ == "__main__":
    main()
