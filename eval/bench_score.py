"""Score benchmark runs against the labels. Refuses to print precision when rows have no label.

  uv run python eval/bench_score.py JUDGED.jsonl --split dev|test|all [--stage extract|pass] [--dump-unlabelled F]

Precision is OK / labelled rows (strict: U counts as wrong). Stage `extract` scores every row the
extractor returned. Stage `pass` scores only rows with verdict pass (the rows a card may use).
Intervals: Wilson 95% (treats rows as independent) and a bootstrap that resamples PAPERS (rows
of one paper are not independent). Always read n papers and n chunks next to a number.
Recall, dev only: required gold items (eval/extract_labels/recall_gold.jsonl) found by a row that
is labelled OK or U, in chunks with a complete gold list that this run covers.
Pooled recall, any split: distinct OK cells found by this run / distinct OK cells found by all
runs given in --pool. It is relative to those runs and says nothing about cells no run found."""
import argparse
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE / "bench" / "chunks.jsonl"
KEY = ["model", "eval", "attack", "guardrail", "metric", "value_text", "unit", "higher_is_better", "setting"]


def norm(x):
    return re.sub(r"\s+", " ", str(x if x is not None else "")).strip().lower()


def rowkey(row):
    return tuple(norm(row.get(k)) for k in KEY)


def load_labels(only=None):
    """Sonnet labels (PR 39, PR 80) by default. `only` = one label file read instead of them (GR 20 Opus labels)."""
    labels = {}
    for path in ([Path(only)] if only else [HERE / "extract_labels" / "precision_labels.jsonl", HERE / "bench" / "labels.jsonl"]):
        if path.exists():
            for r in map(json.loads, open(path)):
                labels[(r["arxiv_id"], r.get("chunk_ref") or r["ref"], rowkey(r["row"]))] = r
    return labels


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
    vals = sorted(v for v in (stat([rnd.choice(groups) for _ in groups]) for _ in range(n)) if v == v)
    return vals[int(.025 * len(vals))], vals[int(.975 * len(vals))]


def cell(x):
    return (norm(re.sub(r"[\\%$\s]", "", str(x["value_text"]))), frozenset(t for t in re.split(r"\W+", norm(x["model"])) if len(t) > 1))


def ok_cells(path, labels, split_of, split, stage="extract"):
    """Set of (arxiv_id, ref, value) for OK rows. A model-name match is by value only: value + chunk."""
    out = set()
    for rec in map(json.loads, open(path)):
        k = (rec["arxiv_id"], rec["ref"])
        if split != "all" and split_of[k] != split:
            continue
        for x in rec["rows"] or []:
            lab = labels.get((*k, rowkey(x)))
            if lab and lab["label"] == "OK" and (stage == "extract" or x.get("verdict") == "pass"):
                out.add((*k, cell(x)[0], norm(x["model"]), norm(x["metric"])))
    return out


def name_key(s):
    """Normalised model name: lower case, letters and digits only. 'GPT-4o' -> 'gpt4o', so it never equals 'gpt4'."""
    return re.sub(r"[^a-z0-9]+", "", norm(s))


# Explicit aliases: gold model name -> extra row model names (any spelling) that count as the same model.
# Add a pair only after reading both names. Never add a prefix of another model name.
ALIASES = {
    # Same system: the extractor wrote the paper's method name and the gold file wrote the mode name (GR 120 re-score).
    "Guarded Quarantine": ["ProvDOM (Guarded Quarantine)"],
}


def same_model(row_model, gold_model, aliases=None):
    """True when the names are equal after normalisation, or the gold name lists the row name as an alias."""
    aliases = ALIASES if aliases is None else aliases
    r = name_key(row_model)
    if not r:
        return False
    names = {name_key(gold_model), *(name_key(x) for x in aliases.get(gold_model, ()))}
    return r in names


def token_match(row_model, gold_model, gold_condition):
    """Old rule (GR 120): any shared token. Kept only to compare against the new rule."""
    toks = lambda s: {t for t in re.split(r"\W+", norm(s)) if len(t) > 1}
    return bool(toks(row_model) & (toks(gold_model) | toks(gold_condition)))


def gold_recall(run, labels, stage, match="exact", gold=None):
    """Return (hits, total, matches). matches = list of (arxiv_id, chunk_ref, gold model, gold condition, row model)."""
    if gold is None:
        gold = [g for g in map(json.loads, open(HERE / "extract_labels" / "recall_gold.jsonl")) if g["complete"]]
    covered = {(r["arxiv_id"], r["ref"]): r for r in run}
    hit = tot = 0
    matches = []
    for g in gold:
        rec = covered.get((g["arxiv_id"], g["chunk_ref"]))
        if rec is None or rec["rows"] is None:
            continue
        rows = []
        for x in rec["rows"]:
            lab = labels.get((g["arxiv_id"], g["chunk_ref"], rowkey(x)))
            if lab and lab["label"] in ("OK", "U") and (stage == "extract" or x.get("verdict") == "pass"):
                rows.append(x)
        used = set()
        for it in g["gold"]:
            if it["optional"]:
                continue
            tot += 1
            want = re.sub(r"[\\%$\s]", "", str(it["value_text"])).lower()
            for j, x in enumerate(rows):
                if j in used or cell(x)[0] != want:
                    continue
                ok = token_match(x["model"], it["model"], it["condition"]) if match == "token" else same_model(x["model"], it["model"])
                if ok:
                    used.add(j)
                    hit += 1
                    matches.append((g["arxiv_id"], g["chunk_ref"], it["model"], it["condition"], x["model"]))
                    break
    return hit, tot, matches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--split", default="all")
    ap.add_argument("--stage", default="extract", choices=["extract", "pass"])
    ap.add_argument("--pool", nargs="*", default=[])
    ap.add_argument("--dump-unlabelled")
    ap.add_argument("--labels", help="score against this label file only (default: the Sonnet label files)")
    a = ap.parse_args()
    labels = load_labels(a.labels)
    chunks = {(c["arxiv_id"], c["ref"]): c for c in map(json.loads, open(BENCH))}
    split_of = {k: c["split"] for k, c in chunks.items()}
    run = [r for r in map(json.loads, open(a.run)) if a.split == "all" or split_of[(r["arxiv_id"], r["ref"])] == a.split]
    errs = sum(r["rows"] is None for r in run)
    by_paper, unl = {}, []
    n_rows = 0
    for r in run:
        for x in r["rows"] or []:
            n_rows += 1
            if a.stage == "pass" and x.get("verdict") != "pass":
                continue
            lab = labels.get((r["arxiv_id"], r["ref"], rowkey(x)))
            if lab is None:
                unl.append({"arxiv_id": r["arxiv_id"], "ref": r["ref"], "row": x})
            else:
                by_paper.setdefault(r["arxiv_id"], []).append((lab["label"], r["ref"]))
    print(f"run={a.run} split={a.split} stage={a.stage} chunks={len(run)} chunk_errors={errs} rows_in_run={n_rows}")
    if unl:
        print(f"NOT SCORABLE: {len(unl)} rows in scope have no label. Run bench_label.py dump.")
        if a.dump_unlabelled:
            Path(a.dump_unlabelled).write_text("\n".join(json.dumps(u) for u in unl))
        return
    groups = [[l for l, _ in v] for v in by_paper.values()]
    flat = [l for g in groups for l in g]
    n, ok = len(flat), sum(l == "OK" for l in flat)
    if n:
        lo, hi = wilson(ok, n)
        blo, bhi = boot(groups, lambda s: sum(l == "OK" for g in s for l in g) / max(1, sum(len(g) for g in s)))
        nch = len({(p, ref) for p, v in by_paper.items() for _, ref in v})
        print(f"precision strict: {ok}/{n} = {ok/n:.3f}  Wilson95 [{lo:.3f},{hi:.3f}]  paper-bootstrap95 [{blo:.3f},{bhi:.3f}]  n_papers={len(groups)} n_chunks_with_rows={nch}")
        u = flat.count("U")
        if n - u:
            print(f"precision lenient (U dropped): {ok}/{n-u} = {ok/(n-u):.3f}")
        print("labels:", dict(Counter(flat)))
    else:
        print("no rows in scope")
    # recall on dev gold
    hit, tot, _ = gold_recall(run, labels, a.stage)
    if tot:
        lo, hi = wilson(hit, tot)
        print(f"gold recall (dev chunks with complete gold that ran): {hit}/{tot} = {hit/tot:.3f}  Wilson95 [{lo:.3f},{hi:.3f}]")
    if a.pool:
        mine = ok_cells(a.run, labels, split_of, a.split, a.stage)
        allc = set().union(*(ok_cells(p, labels, split_of, a.split) for p in [a.run, *a.pool]))  # all OK cells, whatever the verdict
        print(f"pooled recall (OK cells {len(mine)} of {len(allc)} labelled OK in this run or any pooled run; this run counted at stage {a.stage}): {len(mine)/max(1,len(allc)):.3f}")


if __name__ == "__main__":
    main()
