"""Stratified false-negative audit of local gate rejections (GR 51).

A false negative is a lead that the local gate rejected and a reader would have listed. The audit draws a sample of the
rejections, weights it toward the leads that the model was least sure about and the leads with a safety or interp keyword,
and scores a label for each sampled lead.

  python3 bench/fn_audit.py population                          # count the rejections the local gate made (reads ledgers only)
  python3 bench/fn_audit.py prefetch --dir DIR                  # cache the pages of every rejected lead (public reads, no model)
  python3 bench/fn_audit.py rerun --dir DIR                     # judge every rejected lead again, with logprobs (local endpoint)
  python3 bench/fn_audit.py sample --dir DIR --n 24             # draw the stratified sample, write leads/research/fn-audit-sample.json
  python3 bench/fn_audit.py show --dir DIR [--start 0 --limit 6]  # print sampled leads and their pages, without the gate verdict
  python3 bench/fn_audit.py score                               # false-negative rate per stratum and overall, from the label file
  python3 bench/fn_audit.py bench                               # false-negative rate of each bake-off run against the hand labels

`rerun` needs GLASSBAY_DIR (a glassbay checkout with catalogs/). Its calls go only to the endpoint in gpu/STATUS.json, at most 4 at a time.
No ledger or database is written. The page cache and the rerun rows go to --dir (keep it outside the repo).
A periodic review draws a new sample (`sample --sample-file NEW.json --seed N`), a person labels it, and `score` reads both files.
The rerun rows of the GR 51 sample are in leads/research/fn-audit-rerun.jsonl. To draw that sample again, copy them to DIR/rerun.jsonl.
Labels: leads/research/fn-audit-labels.json = {"labeller": ..., "labels": {key: {"label": "in"|"out"|"either", "note": ...}}}.
"""
import argparse
import json
import math
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent / "leads/research"
LEDGERS = RESEARCH / "catalog-ledgers"
SAMPLE = RESEARCH / "fn-audit-sample.json"
LABELS = RESEARCH / "fn-audit-labels.json"
RESULTS = HERE / "results"
MAX_CONCURRENCY = 4
CONFIDENT = 0.9  # A rejection whose weakest "no" answer has a token probability under this is uncertain.
LOCAL = ("gpt-oss-20b", "Qwen3.6")  # Substrings of the local judges. A ledger verdict that only these judges made is a local rejection.
KEYWORDS = re.compile(
    r"safe|harm|toxic|jailbreak|red.?team|refus|sycophan|decepti|sandbag|scheming|alignment|bias|injection|backdoor|trojan|"
    r"unlearn|misuse|attack|adversar|guard|moderat|interpretab|\bsaes?\b|autoencoder|transcoder|probe|probing|steering|circuit|"
    r"activation|mechanistic|logit.lens|incident|failure|audit|hallucinat|truthful|persuasi|manipulat|power.seek|oversight|monitor",
    re.I)
STRATA = ("uncertain+keyword", "uncertain", "keyword", "other")
WEIGHTS = {"uncertain+keyword": 4.0, "uncertain": 3.0, "keyword": 3.0, "other": 1.0}  # Allocation weight per lead of the stratum.


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def is_local_rejection(record):
    gate = record.get("gate") or {}
    judges = gate.get("judges") or []
    return gate.get("verdict") == "out" and bool(judges) and all(any(m in j for m in LOCAL) for j in judges)


def population(ledgers=LEDGERS):
    """Every local rejection: [{catalog, key, name, reason, judges, keyword, sources, record}] in a fixed order."""
    rows = []
    for path in sorted(Path(ledgers).glob("*.json")):
        for key, record in sorted(json.loads(path.read_text())["candidates"].items()):
            if is_local_rejection(record):
                gate = record["gate"]
                text = " ".join([record.get("name", ""), record.get("snippet") or "", *record.get("tags", [])])
                rows.append({"catalog": path.stem, "key": key, "name": record.get("name", key), "reason": gate["reason"],
                             "judges": gate["judges"], "keyword": bool(KEYWORDS.search(text)),
                             "sources": record.get("sources", []), "record": record})
    return rows


def token_offsets(content):
    """(text, [(start, end, logprob)]) of a logprobs content list."""
    offsets, pos, parts = [], 0, []
    for item in content:
        token = item.get("token", "")
        offsets.append((pos, pos + len(token), item["logprob"]))
        parts.append(token)
        pos += len(token)
    return "".join(parts), offsets


def weakest_no(text, offsets):
    """Probability of the weakest "false" among the four answers of the last JSON answer in `text`, or None when none is false.
    `offsets` = [(start, end, logprob)] per token of `text`."""
    weakest = None
    for key in ("usable", "useful", "original", "credible"):
        found = list(re.finditer(rf'"{key}"\s*:\s*(true|false)', text))
        if not found or found[-1].group(1) != "false":
            continue
        start = found[-1].start(1)
        for lo, hi, logprob in offsets:
            if lo <= start < hi:
                weakest = math.exp(logprob) if weakest is None else min(weakest, math.exp(logprob))
                break
    return weakest


def rejection_confidence(result):
    """Confidence of a rejection in one raw model result: the token probability of its weakest "false". None when no logprobs or no "false"."""
    logprobs = (result["choices"][0].get("logprobs") or {}).get("content")
    if not logprobs:
        return None
    return weakest_no(*token_offsets(logprobs))


def stratum(row, rerun):
    """uncertain: the rerun says in, gave no confidence, or its weakest "no" has probability under CONFIDENT. keyword: a safety or interp keyword in the lead."""
    again = rerun.get((row["catalog"], row["key"]))
    uncertain = bool(again) and (again["verdict"] != "out" or again["conf"] is None or again["conf"] < CONFIDENT)
    return "uncertain+keyword" if uncertain and row["keyword"] else "uncertain" if uncertain else "keyword" if row["keyword"] else "other"


def allocate(sizes, n, weights=WEIGHTS, floor=3):
    """Sample size per stratum: proportional to weight x size, at least `floor` (or the whole stratum), summing to n. Largest remainder."""
    n = min(n, sum(sizes.values()))
    mass = {s: weights[s] * sizes[s] for s in sizes}
    total = sum(mass.values()) or 1
    raw = {s: n * mass[s] / total for s in sizes}
    take = {s: min(sizes[s], max(int(raw[s]), floor)) for s in sizes}
    while sum(take.values()) < n:
        room = [s for s in sizes if take[s] < sizes[s]]
        take[max(room, key=lambda s: raw[s] - take[s])] += 1
    while sum(take.values()) > n:
        over = [s for s in sizes if take[s] > min(floor, sizes[s])]
        take[min(over, key=lambda s: raw[s] - take[s])] -= 1
    return take


def draw(rows, rerun, n, seed):
    """Stratified sample. Returns ({stratum: [row]}, {stratum: size})."""
    groups = {s: [] for s in STRATA}
    for row in rows:
        groups[stratum(row, rerun)].append(row)
    sizes = {s: len(v) for s, v in groups.items()}
    take = allocate(sizes, n)
    rng = random.Random(seed)
    return {s: rng.sample(groups[s], take[s]) for s in STRATA}, sizes


def estimate(sizes, counts, seed=51, reps=200000):
    """Population false-negative rate from per-stratum (k positives, n labelled): (rate, low, high).

    rate is the stratum-weighted k/n. A stratum with no label takes the pooled rate. The interval is a 95% interval from
    stratified Beta(k+0.5, n-k+0.5) draws (Jeffreys prior), so a stratum with 0 or n positives, or no label, keeps a width.
    It has no finite-population correction. It is widened to hold `rate` when the prior moves the draws past it."""
    total = sum(sizes.values())
    labelled = sum(n for _, n in counts.values())
    if not total or not labelled:
        return (float("nan"),) * 3
    pooled = sum(k for k, _ in counts.values()) / labelled
    strata = [(sizes[s] / total, *counts.get(s, (0, 0))) for s in sizes if sizes[s]]
    rate = sum(w * (k / n if n else pooled) for w, k, n in strata)
    rng = random.Random(seed)
    draws = sorted(sum(w * rng.betavariate(k + 0.5, n - k + 0.5) for w, k, n in strata) for _ in range(reps))
    return rate, min(rate, draws[int(0.025 * reps)]), max(rate, draws[int(0.975 * reps) - 1])


def load_rerun(folder):
    path = Path(folder) / "rerun.jsonl"
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            rows[row["catalog"], row["key"]] = row
    return rows


# ---- commands ----

def count_by(rows, field):
    out = {}
    for r in rows:
        value = r[field] if not isinstance(r[field], list) else tuple(r[field])
        out[value] = out.get(value, 0) + 1
    return out


def cmd_population(args):
    rows = population()
    print(f"local rejections: {len(rows)}")
    for field in ("catalog", "reason", "judges", "sources"):
        print(f"  by {field}: {count_by(rows, field)}")
    print(f"  with a keyword: {sum(r['keyword'] for r in rows)}")


def cmd_rerun(args):
    if not os.environ.get("GLASSBAY_DIR"):
        sys.exit("Set GLASSBAY_DIR to a glassbay checkout (needs catalogs/spec.json). Do not use the working tree on evaluations-label.")
    sys.path.insert(0, str(HERE))
    import gate_bakeoff as bake  # noqa: E402  (puts leads/ on sys.path)
    import catalog_gate  # noqa: E402
    base_url, model = bake.active_endpoint()
    read = bake.cached_read(Path(args.dir) / "pages")
    done = load_rerun(args.dir)
    rows = [r for r in population() if (r["catalog"], r["key"]) not in done]
    if args.limit:
        rows = rows[: args.limit]
    print(f"model {model} at {base_url}; {len(rows)} leads to run, {len(done)} done", flush=True)
    out = Path(args.dir) / "rerun.jsonl"
    lock, t0 = threading.Lock(), time.monotonic()

    def one(row):
        if time.monotonic() - t0 > args.max_seconds:
            return None
        raw = []

        def send(body):
            bake.active_endpoint()
            result, _ = bake.call_local(base_url, {**body, "model": model, "logprobs": True}, args.timeout)
            if not body.get("continue_final_message") or not raw:
                raw.clear()
            raw.append(result)
            return result
        base = {"catalog": row["catalog"], "key": row["key"], "ledger_reason": row["reason"]}
        try:
            pages = catalog_gate.read_pages(row["record"], read)
            if not pages:
                return {**base, "verdict": "out", "reason": "unread", "conf": None, "pages": 0}
            answer = catalog_gate.judge(model, row["catalog"], row["record"], pages, send=send, hide_self=True)
            conf = rejection_confidence(raw[-1]) if raw and answer["verdict"] == "out" else None
            return {**base, "verdict": answer["verdict"], "reason": answer["reason"], "conf": conf, "pages": len(pages), "why": answer["why"]}
        except Exception as error:  # One bad lead must not end the run. A later run retries it.
            print(f"{row['key']}: {type(error).__name__}: {str(error)[:120]}", flush=True)
            return None

    with ThreadPoolExecutor(args.concurrency) as pool:
        for result in pool.map(one, rows):
            if result:
                with lock, out.open("a") as handle:
                    handle.write(json.dumps(result) + "\n")
    print(f"rerun rows: {len(load_rerun(args.dir))} of {len(population())}")


def cmd_prefetch(args):
    """Cache the release and paper page of every rejected lead. Public reads through catalog_gate.read_pages, no model."""
    sys.path.insert(0, str(HERE))
    import gate_bakeoff as bake  # noqa: E402
    import catalog_gate  # noqa: E402
    read = bake.cached_read(Path(args.dir) / "pages")
    rows = population()
    with ThreadPoolExecutor(4) as pool:
        loaded = list(pool.map(lambda r: len(catalog_gate.read_pages(r["record"], read)), rows))
    print(f"prefetched {len(rows)} leads; pages per lead: min {min(loaded)} max {max(loaded)}; leads with no page: {loaded.count(0)}")


def cmd_sample(args):
    rerun = load_rerun(args.dir)
    rows = population()
    if not rerun:
        print("no rerun rows: every lead is judged by keyword only (uncertainty stratum is empty)")
    drawn, sizes = draw(rows, rerun, args.n, args.seed)
    out = {"note": "Drawn before any label. Strata: uncertain = rerun verdict in, or weakest 'no' probability under "
                   f"{CONFIDENT}; keyword = safety or interp keyword in name, snippet or tags. Reproduce: bench/fn_audit.py sample --seed {args.seed} --n {args.n}.",
           "seed": args.seed, "n": sum(len(v) for v in drawn.values()), "population": len(rows), "sizes": sizes,
           "leads": [{"catalog": r["catalog"], "key": r["key"], "name": r["name"], "stratum": s} for s, v in drawn.items() for r in v]}
    SAMPLE.write_text(json.dumps(out, indent=1) + "\n")
    print(f"sample {out['n']} of {out['population']}; stratum sizes {sizes}; drawn {({s: len(v) for s, v in drawn.items()})}")
    reruns = list(rerun.values())
    if reruns:
        confs = sorted(r["conf"] for r in reruns if r["conf"] is not None)
        print(f"rerun: n={len(reruns)}; verdict out {sum(r['verdict'] == 'out' for r in reruns)}, in {sum(r['verdict'] == 'in' for r in reruns)}; "
              f"conf n={len(confs)} median {confs[len(confs) // 2]:.3f} min {confs[0]:.3f}")


def clip(text, chars):
    """The part of a page that holds content: after the site navigation of GitHub and Hugging Face pages, from the abstract on arXiv."""
    for marker in ("to refresh your session.", "dataset card", "model card", "abstract:"):
        if marker in text:
            text = text.rsplit(marker, 1)[-1] if marker.startswith("to refresh") else text.split(marker, 1)[-1]
            break
    return text.strip()[:chars]


def cmd_show(args):
    sys.path.insert(0, str(HERE))
    import gate_bakeoff as bake  # noqa: E402
    import catalog_gate  # noqa: E402
    sample = json.loads(SAMPLE.read_text())
    read = bake.cached_read(Path(args.dir) / "pages")
    ledgers = {p.stem: json.loads(p.read_text())["candidates"] for p in LEDGERS.glob("*.json")}
    for i, lead in enumerate(sample["leads"][args.start: args.start + args.limit], args.start):
        record = ledgers[lead["catalog"]][lead["key"]]
        meta = {k: record[k] for k in ("name", "links", "downloads", "released", "license", "snippet", "tags") if record.get(k) not in (None, "", [])}
        print(f"=== {i} {lead['key']}\n{json.dumps(meta, ensure_ascii=False)[:700]}")
        for url, text in catalog_gate.read_pages(record, read).items():
            print(f"--- {url}\n{clip(text, args.chars)}")


def cmd_score(args):
    sample, labels = json.loads(SAMPLE.read_text()), json.loads(LABELS.read_text())
    given = labels["labels"]
    counts, rows = {s: [0, 0] for s in STRATA}, {s: [0, 0, 0] for s in STRATA}  # counts: positives, labelled. rows: positives, labelled, either.
    missing = 0
    for lead in sample["leads"]:
        entry = given.get(lead["key"])
        if not entry:
            missing += 1
            continue
        s, label = lead["stratum"], entry["label"]
        if label == "either":
            rows[s][2] += 1
            continue
        rows[s][1] += 1
        rows[s][0] += label == "in"
    print(f"labeller: {labels.get('labeller')}; sampled {sample['n']}; unlabelled {missing}; population {sample['population']}")
    print(f"{'stratum':20} {'N':>4} {'n':>3} {'in':>3} {'either':>6} {'FN rate':>8} {'95% Wilson':>14}")
    for s in STRATA:
        k, n, e = rows[s]
        low, high = wilson(k, n)
        print(f"{s:20} {sample['sizes'][s]:>4} {n:>3} {k:>3} {e:>6} {k / n if n else float('nan'):>8.3f} {f'{low:.2f} to {high:.2f}':>14}")
    k, n = sum(r[0] for r in rows.values()), sum(r[1] for r in rows.values())
    low, high = wilson(k, n)
    print(f"{'pooled (unweighted)':20} {sample['population']:>4} {n:>3} {k:>3} {sum(r[2] for r in rows.values()):>6} {k / n if n else float('nan'):>8.3f} {f'{low:.2f} to {high:.2f}':>14}")
    rate, lo, hi = estimate(sample["sizes"], {s: (rows[s][0], rows[s][1]) for s in STRATA}, seed=sample["seed"])
    print(f"population estimate (stratum-weighted, 95% interval from Beta draws): {rate:.3f} ({lo:.3f} to {hi:.3f}); "
          f"about {rate * sample['population']:.0f} of {sample['population']} rejections ({lo * sample['population']:.0f} to {hi * sample['population']:.0f})")
    keep = sum(1 for lead in sample["leads"] if given.get(lead["key"], {}).get("label") == "in")
    for lead in sample["leads"]:
        if given.get(lead["key"], {}).get("label") == "in":
            print(f"  FN: {lead['key']} [{lead['stratum']}] {given[lead['key']].get('note', '')[:150]}")
    return keep


def cmd_bench(args):
    labels = json.loads((RESEARCH / "gate-labels.json").read_text())
    truth = {key: label for split in ("labels", "heldout") for cat in labels[split].values() for key, label in cat.items()}
    print(f"{'run':52} {'labelled in':>11} {'rejected':>8} {'FN rate':>8} {'95% Wilson':>12}")
    for path in sorted(RESULTS.glob("gate-*.json")):
        rows = json.loads(path.read_text())["rows"]
        positives = [r for r in rows if truth.get(r["key"]) == "in"]
        k = sum(r["verdict"] == "out" for r in positives)
        low, high = wilson(k, len(positives))
        print(f"{path.stem:52} {len(positives):>11} {k:>8} {k / len(positives) if positives else float('nan'):>8.3f} {f'{low:.2f} to {high:.2f}':>12}")


def main():
    global SAMPLE, LABELS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("population")
    r = sub.add_parser("rerun")
    r.add_argument("--dir", required=True)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--concurrency", type=int, default=4)
    r.add_argument("--max-seconds", type=float, default=3000)
    r.add_argument("--timeout", type=float, default=240)
    f = sub.add_parser("prefetch")
    f.add_argument("--dir", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--dir", required=True)
    s.add_argument("--n", type=int, default=24)
    s.add_argument("--seed", type=int, default=51)
    w = sub.add_parser("show")
    w.add_argument("--dir", required=True)
    w.add_argument("--start", type=int, default=0)
    w.add_argument("--limit", type=int, default=6)
    w.add_argument("--chars", type=int, default=2500)
    sub.add_parser("score")
    sub.add_parser("bench")
    for p in sub.choices.values():
        p.add_argument("--sample-file", type=Path, default=SAMPLE, help="the sample (default: the GR 51 sample)")
        p.add_argument("--labels-file", type=Path, default=LABELS, help="the labels (default: the GR 51 labels)")
    args = ap.parse_args()
    SAMPLE, LABELS = args.sample_file, args.labels_file
    if getattr(args, "concurrency", 1) > MAX_CONCURRENCY or getattr(args, "concurrency", 1) < 1:
        ap.error(f"--concurrency must be between 1 and {MAX_CONCURRENCY}")
    {"population": cmd_population, "rerun": cmd_rerun, "prefetch": cmd_prefetch, "sample": cmd_sample, "show": cmd_show, "score": cmd_score, "bench": cmd_bench}[args.cmd](args)


if __name__ == "__main__":
    main()
