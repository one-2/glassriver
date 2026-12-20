"""Score prompts/multiagent_gate.md against a gold file (GR 213). Local model, USD 0. Prints totals only.

    python3 eval/multiagent_gate_eval.py GOLD.jsonl [KNOWN.jsonl] --runs 3

GOLD rows: arxiv_id, title, abstract, include, catalogue, stratum, stratum_population.
KNOWN rows (optional): arxiv_id, include, and title and abstract (else both come from the corpus). Recall is
measured on the rows with include true. KNOWN is for reporting, not for tuning.

Reports precision, recall, F1, a stratified bootstrap 95% interval (the same method and seed as the
benchmark scorer), Wilson 95% intervals, corpus-weighted precision, catalogue accuracy, known-positive recall,
the keyword "multi-agent" baseline on the same rows, and wall time.

There is no gate.md baseline: gate.md asks for quantitative safety results, not this label.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import multiagent_classify as mc  # noqa: E402
from multiagent_classify import gather_bounded  # noqa: E402

KEYWORD = re.compile(r"multi-?agent", re.I)
RESAMPLES = 2000
SEED = 213
METRICS = ("precision", "recall", "f1", "weighted_precision", "catalogue_accuracy", "known_recall")


class InputError(Exception):
    pass


def load(path, required) -> dict:
    """JSONL keyed by arxiv_id. An error names the line, never its content."""
    rows = {}
    try:
        with open(path, encoding="utf-8-sig") as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    raise InputError(f"{path}: line {n}: not valid JSON") from None
                if not isinstance(row, dict) or any(k not in row for k in required):
                    raise InputError(f"{path}: line {n}: need fields {', '.join(required)}")
                if not isinstance(row["arxiv_id"], str) or not isinstance(row["include"], bool):
                    raise InputError(f"{path}: line {n}: arxiv_id must be a string, include a boolean")
                if row["arxiv_id"] in rows:
                    raise InputError(f"{path}: line {n}: duplicate arxiv_id")
                rows[row["arxiv_id"]] = row
    except (OSError, UnicodeDecodeError) as e:
        raise InputError(f"{path}: cannot read ({type(e).__name__})") from None
    if not rows:
        raise InputError(f"{path}: no rows")
    return rows


def load_gold(path) -> dict:
    return load(path, ("arxiv_id", "title", "abstract", "include", "catalogue", "stratum", "stratum_population"))


def load_known(path, db) -> tuple[dict, dict]:
    """(positive rows with a title and an abstract, counts)."""
    rows = load(path, ("arxiv_id", "include"))
    positives = {a: r for a, r in rows.items() if r["include"]}
    missing = [a for a, r in positives.items() if not (r.get("title") and r.get("abstract"))]
    if missing:
        corpus = {a: (t, x) for a, t, x in mc.corpus_rows(db)}
        for a in missing:
            found = corpus.get(a) or corpus.get(re.sub(r"v\d+$", "", a))
            if found:
                positives[a] = {**positives[a], "title": found[0], "abstract": found[1]}
    usable = {a: r for a, r in positives.items() if r.get("title") and r.get("abstract")}
    return usable, {"rows": len(rows), "include_true": len(positives), "scored": len(usable),
                    "without_abstract": len(positives) - len(usable)}


def keyword(row) -> dict:
    """The baseline: include when the title or abstract says "multi-agent" or "multiagent"."""
    return {"include": bool(KEYWORD.search(f"{row['title']} {row['abstract']}")), "catalogue": None}


def prf(pairs) -> dict:
    """pairs: (gold, predicted). None means undefined."""
    tp = sum(g and p for g, p in pairs)
    fp = sum(p and not g for g, p in pairs)
    fn = sum(g and not p for g, p in pairs)
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None}


def bootstrap(strata, resamples=RESAMPLES, seed=SEED) -> dict:
    """95% percentile intervals. Resamples within each stratum."""
    rng = random.Random(seed)
    values = {"precision": [], "recall": [], "f1": []}
    for _ in range(resamples):
        pairs = []
        for key in sorted(strata):
            pairs += rng.choices(strata[key], k=len(strata[key]))
        for k, v in prf(pairs).items():
            if k in values and v is not None:
                values[k].append(v)
    out = {}
    for k, v in values.items():
        v.sort()
        out[k] = (v[int(0.025 * (len(v) - 1))], v[round(0.975 * (len(v) - 1))]) if v else None
    return out


def wilson(k: int, n: int, z: float = 1.96):
    if not n:
        return None
    p, d = k / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def score(gold: dict, pred: dict, known_pred: dict | None = None) -> dict:
    """gold: arxiv_id -> gold row. pred: arxiv_id -> {include, catalogue}. known_pred: predictions of the
    known positives."""
    sizes = Counter(g["stratum"] for g in gold.values())
    strata, pairs = {}, []
    weighted_tp = weighted_predicted = 0.0
    hits = []
    for a in sorted(gold):
        g, p = gold[a], pred[a]
        pair = (g["include"], p["include"])
        pairs.append(pair)
        strata.setdefault(g["stratum"], []).append(pair)
        if p["include"]:
            weight = g["stratum_population"] / sizes[g["stratum"]]
            weighted_predicted += weight
            if g["include"]:
                weighted_tp += weight
                hits.append(p["catalogue"] == g["catalogue"])
    m = prf(pairs)
    known = [p["include"] for p in known_pred.values()] if known_pred else []
    return {**m, "n": len(pairs), "positives": m["tp"] + m["fn"], "predicted": m["tp"] + m["fp"],
            "intervals": bootstrap(strata),
            "wilson_precision": wilson(m["tp"], m["tp"] + m["fp"]),
            "wilson_recall": wilson(m["tp"], m["tp"] + m["fn"]),
            "weighted_precision": weighted_tp / weighted_predicted if weighted_predicted else None,
            "catalogue_accuracy": sum(hits) / len(hits) if hits and any(p["catalogue"] for p in pred.values()) else None,
            "known_recall": sum(known) / len(known) if known else None,
            "known_hits": sum(known), "known_n": len(known)}


def fmt(x) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def span(x) -> str:
    return "n/a" if x is None else f"[{x[0]:.3f}, {x[1]:.3f}]"


def report(name: str, r: dict) -> list[str]:
    lines = [f"{name}: n={r['n']} gold_positives={r['positives']} predicted_positives={r['predicted']} "
             f"tp={r['tp']} fp={r['fp']} fn={r['fn']}"]
    for k in ("precision", "recall", "f1"):
        line = f"  {k}={fmt(r[k])} bootstrap95={span(r['intervals'][k])}"
        if k != "f1":
            line += f" wilson95={span(r['wilson_' + k])}"
        lines.append(line)
    lines.append(f"  corpus_weighted_precision={fmt(r['weighted_precision'])} "
                 f"catalogue_accuracy={fmt(r['catalogue_accuracy'])} (on tp={r['tp']}) "
                 f"known_positive_recall={fmt(r['known_recall'])} ({r['known_hits']}/{r['known_n']})")
    return lines


def summary(name: str, results: list[dict]) -> list[str]:
    """Mean and range over the runs."""
    lines = [f"{name}: mean [min, max] over {len(results)} runs"]
    for k in METRICS:
        v = [r[k] for r in results if r[k] is not None]
        lines.append(f"  {k}={fmt(sum(v) / len(v))} [{min(v):.3f}, {max(v):.3f}] (defined in {len(v)} runs)"
                     if v else f"  {k}=n/a")
    return lines


async def predict(client, rubric: str, rows: dict, concurrency: int, passes: int = 3) -> tuple[dict, int]:
    """(arxiv_id -> prediction, failed attempts). Every row must get an answer, else InputError."""
    done, failed, kinds = {}, 0, Counter()
    todo = sorted(rows)
    for _ in range(passes):
        results = await gather_bounded(
            todo, lambda a: mc.ask(client, rubric, rows[a]["title"], rows[a]["abstract"]), concurrency)
        todo = []
        for a, got in results:
            if isinstance(got, BaseException):
                failed += 1
                kinds[type(got).__name__] += 1
                todo.append(a)
            else:
                done[a] = got
        if not todo:
            return done, failed
    raise InputError(f"{len(todo)} of {len(rows)} papers got no answer after {passes} passes "
                     f"({dict(kinds)}). Nothing is scored.")


def write_errors(path: Path, gold: dict, pred: dict) -> None:
    """The wrong rows, for error analysis of the train split."""
    with open(path, "w") as f:
        for a in sorted(gold):
            g, p = gold[a], pred[a]
            if g["include"] != p["include"] or (g["include"] and g["catalogue"] != p["catalogue"]):
                f.write(json.dumps({"arxiv_id": a, "gold": [g["include"], g["catalogue"]],
                                    "pred": [p["include"], p["catalogue"]], "reason": p["reason"],
                                    "answers": p.get("answers"),
                                    "title": g["title"]}) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gold", type=Path)
    ap.add_argument("known", type=Path, nargs="?")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--think-tokens", type=int, default=0, help="thinking cap per paper; 0 = thinking off")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--rubric", type=Path, default=mc.RUBRIC)
    ap.add_argument("--db", type=Path, default=mc.CORPUS, help="corpus, for known rows without an abstract")
    ap.add_argument("--log", type=Path, help="append time, rubric sha and totals to this file")
    ap.add_argument("--errors", type=Path, help="write the wrong rows of the last run; only for train.jsonl")
    ap.add_argument("--check", action="store_true", help="load the files, print the counts, call no model")
    args = ap.parse_args(argv)
    if args.runs < 1:
        ap.error("--runs must be 1 or more")
    if not 1 <= args.concurrency <= mc.MAX_CONCURRENCY:
        ap.error(f"--concurrency must be 1 to {mc.MAX_CONCURRENCY}")
    if args.errors and args.gold.resolve().name != "train.jsonl":
        ap.error("--errors writes per-paper rows: it is allowed only for a file named train.jsonl")
    try:
        gold = load_gold(args.gold)
        known, counts = load_known(args.known, args.db) if args.known else ({}, None)
        head = [f"gold={args.gold.name} n={len(gold)} positives={sum(g['include'] for g in gold.values())} "
                f"strata={dict(sorted(Counter(g['stratum'] for g in gold.values()).items()))}"]
        if counts:
            head.append("known: " + " ".join(f"{k}={v}" for k, v in counts.items()))
        if args.check:
            print("\n".join(head))
            return 0
        rubric, sha = mc.load_rubric(args.rubric)
        client = mc.make_client(args.think_tokens)
        head.append(f"rubric_sha={sha} model={client.model} think_tokens={args.think_tokens} "
                    f"runs={args.runs} concurrency={args.concurrency}")
        head.append("gate.md baseline: skipped (gate.md asks for quantitative safety results, not this label)")
        print("\n".join(head), flush=True)
        results, baseline, walls, verdicts, lines = [], [], [], [], []

        async def run():
            try:
                for i in range(1, args.runs + 1):
                    start = time.monotonic()
                    pred, failed = await predict(client, rubric, gold, args.concurrency)
                    wall = time.monotonic() - start
                    known_pred = {}
                    if known:
                        known_pred, more = await predict(client, rubric, known, args.concurrency)
                        failed += more
                    total = time.monotonic() - start
                    results.append(score(gold, pred, known_pred))
                    baseline.append(score(gold, {a: keyword(r) for a, r in gold.items()},
                                          {a: keyword(r) for a, r in known.items()}))
                    walls.append(total)
                    verdicts.append(pred)
                    text = report(f"run {i} rubric", results[-1]) + [
                        f"  wall_time_s gold={wall:.1f} total={total:.1f} failed_attempts={failed}"]
                    text += report(f"run {i} keyword baseline", baseline[-1])
                    lines.extend(text)
                    print("\n".join(text), flush=True)
            finally:
                await client.aclose()

        asyncio.run(run())
        changed = sum(len({v[a]["include"] for v in verdicts}) > 1 for a in gold)
        text = summary("rubric", results) + summary("keyword baseline", baseline)
        text.append(f"papers whose include differs between runs: {changed} of {len(gold)}")
        text.append(f"wall_time_s mean={sum(walls) / len(walls):.1f} [{min(walls):.1f}, {max(walls):.1f}]")
        print("\n".join(text), flush=True)
        if args.errors:
            write_errors(args.errors, gold, verdicts[-1])
        if args.log:
            stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            args.log.parent.mkdir(parents=True, exist_ok=True)
            with open(args.log, "a") as f:
                f.write(f"\n## {stamp} {args.gold.name} rubric {sha}\n\n```\n"
                        + "\n".join(head + lines + text) + "\n```\n")
        return 0
    except InputError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
